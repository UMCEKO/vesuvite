//! The title's reservations of memory, with the labels the title gave them.
//!
//! On the console every reservation says who may touch the memory:
//! `XMemVirtualAlloc`'s flags name the processors that reach it (CPU, GPU or
//! both) and its protection carries, above the host's bits, the GPU's access
//! (none, read-only, read-write), write-combining and coherence. The host has
//! no such bits and `larp_hle` drops them when it makes the reservation;
//! this table keeps them, by address.
//!
//! In diagnostics builds it also counts, per reservation, what this crate
//! does with the memory: the refreshes asked of its host copies of buffers,
//! the bytes read from it into them, the bytes read from it for any purpose
//! (textures, compares and diagnostics too), and the bytes fetched back and
//! compared after submissions. That is the title's own classification of memory set against
//! our copying, logged with the copy statistics.

// Only diagnostics builds count and log.
#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

/// What is counted per reservation.
#[derive(Clone, Copy)]
enum Count {
    /// Refreshes of a host copy whose range starts here.
    Refreshes,
    /// The bytes those refreshes were asked about.
    Asked,
    /// Their time in microseconds.
    RefreshUs,
    /// Reads of title memory into a buffer's host copy that start here.
    Reads,
    /// Bytes read from here into buffers' host copies.
    Read,
    /// Reads of title memory for any purpose that start here.
    AllReads,
    /// Bytes read from here for any purpose.
    AllRead,
    /// Ranges compared after a submission that start here.
    Compares,
    /// Bytes of here compared after submissions.
    Compared,
    /// Bytes of those written back into title memory.
    WrittenBack,
    /// Microseconds refreshes that start here spent asking the write watch
    /// or the guards which pages were written.
    AskUs,
    /// Bytes read into buffers' host copies, by [`Why`] ([`WHYS`] counts).
    Why,
    /// In memory the GPU owns ([`owned`]): refreshes of
    /// its host copies asked for and not made, and their bytes.
    Kept = 16,
    KeptBytes,
    /// Shader writes declared on its host copies and not compared or put
    /// back, and their bytes.
    Unbacked,
    UnbackedBytes,
    /// The title's GPU copies with a side here, done on the card between
    /// host copies instead of in title memory, and their bytes.
    OnCard,
    OnCardBytes,
    /// Bytes written into title memory here by copies done in title memory
    /// (`crate::host::copy_mapped`), counted only in memory the GPU owns
    /// (copy-backs are [`Count::WrittenBack`]).
    Into,
}

const COUNTS: usize = 23;

/// Why a buffer's host copy read title memory.
#[derive(Clone, Copy)]
pub(crate) enum Why {
    /// The page was never copied before.
    First,
    /// The write watch or the guards said the page was written since.
    Written,
    /// The memory is not watched: copied whole at every refresh.
    Unwatched,
    /// A root view read by the engine's size: copied whole, nothing asked.
    BySize,
    /// A final range, copied once per generation (`crate::finals`).
    Final,
}

const WHYS: usize = 5;
const WHY_WORDS: [&str; WHYS] =
    ["never copied before", "said written", "not watched", "a root view by size", "a final range's one copy"];

struct Region {
    base: usize,
    len: usize,
    /// The allocation type, XMem flags and protection as the title passed
    /// them.
    kind: u32,
    flags: u64,
    protect: u32,
    counts: [AtomicU64; COUNTS],
}

static REGIONS: RwLock<Vec<Region>> = RwLock::new(Vec::new());
/// The same counts for memory in no reservation.
static OUTSIDE: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// The title's alias pool is owned by the GPU: its host copies are the
/// only holders of its bytes.
///
/// The pool is the reservation `xmem_aliaspool_reserve_va` makes for the
/// render targets and pass-lifetime buffers of the alias groups; the
/// placer maps the same physical pages under resources whose pass ranges
/// do not overlap. No CPU write or read of a pool resource's bytes is in
/// the title's code, and no resource there gets initial data.
/// Mirrored like other title memory, every
/// copy-back into one resource's range marked the pages of every resource
/// sharing them as written, and the next refresh of each read them again
/// (128 MB a frame, with no write of the title's there).
///
/// A host copy of a range wholly in the pool is a buffer in the card's
/// memory with no CPU side: it is never refreshed from title memory,
/// shader writes to it are not snapshotted, compared or put back, and the
/// title's GPU copies to or from it are done on the card between host
/// copies (`crate::list`). What still reads or writes pool bytes in title
/// memory is counted per reservation ([`log`]).
///
/// How the title reserves its alias pool: `XMemVirtualAlloc(0, size,
/// MEM_RESERVE | 64 KiB pages, 0x23, 0x2404)` (`xmem_aliaspool_reserve_va`
/// 0x145EB1FA0, its only call). Of the title's 23 calls of
/// `XMemVirtualAlloc` no other passes these three: the pager's pool view
/// reserves with 0x23 and 0x2004 (GPU read-write, not write-combined), the
/// write-combined heap and the graphics heap's region 3 commit, and the
/// latter with flags 0x27. Write-combined, GPU read-write memory that only
/// physical pages ever back.
const POOL: (u32, u64, u32) = (0x2040_2000, 0x23, 0x2404);

/// Who made a range of [`OWNED`] the GPU's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Owner {
    /// An alias pool reservation.
    Pool,
    /// A buffer of the write-combined heap taken from its creation to its
    /// release (`crate::wcheap`).
    Taken,
}

/// The ranges the GPU owns, by start: (end, who made it the GPU's). They do
/// not overlap, so the range an address lies in is the last one starting
/// at or below it: a lookup by address, however many buffers are taken.
/// The alias pool's reservation alive: the title gives a pool back with
/// `VirtualFree`, which we do not see; its next pool's reservation, or
/// another reservation over its addresses, is what says it is gone
/// ([`reserved`]). Taken buffers come and
/// go with the title's creation and release ([`take`], [`untake`]).
static OWNED: RwLock<BTreeMap<usize, (usize, Owner)>> = RwLock::new(BTreeMap::new());
/// Whether [`OWNED`] holds any range (asked first by [`owned`] and
/// [`touches_owned`], which draws and copies call).
static ANY_OWNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Whether [`OWNED`] holds a taken buffer (asked first by [`touches_taken`],
/// which every read of title memory calls): never set without the heap's
/// hooks.
static ANY_TAKEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Taken buffers now, and their bytes.
static TAKEN_NOW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The frame each taken buffer was taken in, by start: said with what met
/// the buffer ([`taken_met`]). Locked after [`OWNED`], never before it.
static TAKEN_FRAME: std::sync::Mutex<BTreeMap<usize, u64>> = std::sync::Mutex::new(BTreeMap::new());

/// The taken buffers sharing a byte with `[at, at + len)`, for a log line:
/// of each its start, its length and the frame it was taken in.
fn taken_met(at: usize, len: usize) -> String {
    let end = at.saturating_add(len.max(1));
    let owned = owned_map();
    let frames = TAKEN_FRAME.lock().unwrap_or_else(|e| e.into_inner());
    let mut met: Vec<String> = meeting(&owned, at, end)
        .filter(|r| r.2 == Owner::Taken)
        .map(|r| match frames.get(&r.0) {
            Some(frame) => format!("{:#x}+{:#x} taken in frame {frame}", r.0, r.1 - r.0),
            None => format!("{:#x}+{:#x}", r.0, r.1 - r.0),
        })
        .collect();
    met.reverse();
    met.join(", ")
}

/// How many of a kind of read of bytes the GPU does not keep in title
/// memory are said one by one ([`stale_read`], [`window_over_taken`]);
/// after them, each one that doubles the count.
const SAID_EACH: u64 = 16;

fn owned_map() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, (usize, Owner)>> {
    OWNED.read().unwrap_or_else(|e| e.into_inner())
}

/// The ranges of `map` sharing a byte with `[at, end)`, highest first.
fn meeting(map: &BTreeMap<usize, (usize, Owner)>, at: usize, end: usize) -> impl Iterator<Item = (usize, usize, Owner)> + '_ {
    map.range(..end).rev().take_while(move |(_, v)| v.0 > at).map(|(&s, &(e, o))| (s, e, o))
}

/// How the title reserves its write-combined heap: `XMemVirtualAlloc(0,
/// size, MEM_COMMIT | MEM_RESERVE | 2 MiB pages, 0x283, 0x2404)` (memtype
/// 2, 0x141E1D4D6, its only call; `xmem_alloc_from_wc_heap` allocates from
/// it). Of the title's 23 calls of `XMemVirtualAlloc` no other passes these
/// three: the coherent heaps pass 0x183 and 0x22004, the nocache arena 64
/// KiB pages and 0x42404, the depth targets' private allocations 0x2004,
/// the alias pool 64 KiB pages and 0x23. CPU write-combined, GPU
/// read-write memory that the title's buffers with cpu_kind 0/1 are
/// allocated from (`crate::wcheap`).
const WC_HEAP: (u32, u64, u32) = (0x2000_3000, 0x283, 0x2404);

/// Lock-free append-only table of `[base, end)` ranges.
///
/// The title reserves only a handful of heaps (one write-combined, a few
/// coherent and committed) and keeps them for the whole run. Up to `INLINE`
/// ranges live in atomic `(base, end)` slots published by a single `Release`
/// store to `count`, so hot queries (`in_wc_heap`, `meets_wc_heap`,
/// `in_coherent`, `in_committed_heap`) take zero locks and zero atomic RMWs.
/// Any further ranges spill into `overflow`.
struct RangeSet<const INLINE: usize> {
    count: AtomicUsize,
    slots: [(AtomicUsize, AtomicUsize); INLINE],
    overflow: RwLock<Vec<(usize, usize)>>,
}

impl<const INLINE: usize> RangeSet<INLINE> {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            slots: [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; INLINE],
            overflow: RwLock::new(Vec::new()),
        }
    }

    /// Inserts `[base, base + len)` unless an existing range already covers it.
    /// Returns `true` if a new entry was added.
    fn add(&self, base: usize, len: usize) -> bool {
        let end = base.saturating_add(len);
        let mut overflow = self.overflow.write().unwrap_or_else(|e| e.into_inner());
        let count = self.count.load(Relaxed);
        let inline = count.min(INLINE);
        for i in 0..inline {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b <= base && end <= e {
                return false;
            }
        }
        if overflow.iter().any(|&(b, e)| b <= base && end <= e) {
            return false;
        }
        if count < INLINE {
            self.slots[count].0.store(base, Relaxed);
            self.slots[count].1.store(end, Relaxed);
            self.count.store(count + 1, Release);
        } else {
            overflow.push((base, end));
            self.count.store(count + 1, Release);
        }
        true
    }

    /// Whether all of `[at, at + len)` lies inside one range; `len == 0` asks
    /// about the single byte at `at`.
    #[inline]
    fn contains(&self, at: usize, len: usize) -> bool {
        let count = self.count.load(Acquire);
        if count == 0 {
            return false;
        }
        let end = at.saturating_add(len.max(1));
        let inline = count.min(INLINE);
        for i in 0..inline {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b <= at && end <= e {
                return true;
            }
        }
        if count <= INLINE {
            return false;
        }
        self.overflow
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|&(b, e)| b <= at && end <= e)
    }

    /// Whether any byte of `[at, at + len)` lies inside a range; `len == 0`
    /// asks about the single byte at `at`.
    #[inline]
    fn meets(&self, at: usize, len: usize) -> bool {
        let count = self.count.load(Acquire);
        if count == 0 {
            return false;
        }
        let end = at.saturating_add(len.max(1));
        let inline = count.min(INLINE);
        for i in 0..inline {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b < end && at < e {
                return true;
            }
        }
        if count <= INLINE {
            return false;
        }
        self.overflow
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|&(b, e)| b < end && at < e)
    }

    #[cfg(feature = "diagnostics")]
    fn parts(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let count = self.count.load(Acquire);
        if count == 0 || from >= to {
            return Vec::new();
        }
        let mut parts = Vec::new();
        let inline = count.min(INLINE);
        for i in 0..inline {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b < to && from < e {
                parts.push((from.max(b), to.min(e)));
            }
        }
        if count > INLINE {
            for &(b, e) in self.overflow.read().unwrap_or_else(|e| e.into_inner()).iter() {
                if b < to && from < e {
                    parts.push((from.max(b), to.min(e)));
                }
            }
        }
        parts.sort_unstable();
        parts
    }
}

/// Inline capacity for [`WC_HEAPS`], [`COHERENT`] and [`COMMITTED`].
const HEAP_INLINE: usize = 8;

/// The write-combined heap's reservations.
static WC_HEAPS: RangeSet<HEAP_INLINE> = RangeSet::new();

/// Whether all of `[at, at + len)` lies in the write-combined heap's
/// reservation; a `len` of 0 asks about the byte at `at`.
#[inline]
pub(crate) fn in_wc_heap(at: usize, len: usize) -> bool {
    WC_HEAPS.contains(at, len)
}

/// Whether any of `[at, at + len)` lies in the write-combined heap.
#[inline]
pub(crate) fn meets_wc_heap(at: usize, len: usize) -> bool {
    WC_HEAPS.meets(at, len)
}

/// The parts of `[from, to)` in the write-combined heap, in order.
#[cfg(feature = "diagnostics")]
pub(crate) fn wc_heap_parts(from: usize, to: usize) -> Vec<(usize, usize)> {
    WC_HEAPS.parts(from, to)
}

/// Whether these arguments of `XMemVirtualAlloc` are the write-combined
/// heap's ([`WC_HEAP`]).
pub(crate) fn is_wc_heap(kind: u32, flags: u64, protect: u32) -> bool {
    (kind, flags, protect) == WC_HEAP
}

/// A reservation of `[base, base + len)` with these arguments: noted if it
/// is the write-combined heap's.
fn wc_heap(base: usize, len: usize, kind: u32, flags: u64, protect: u32) {
    if (kind, flags, protect) != WC_HEAP {
        return;
    }
    if !WC_HEAPS.add(base, len) {
        return;
    }
    tracing::debug!(
        base = format_args!("{base:#x}"),
        len = format_args!("{len:#x}"),
        "write-combined heap: its reservation (its buffers' final ranges)"
    );
}

/// The console's "GPU coherent" label in a reservation's protection. The
/// title's coherent heaps (memtypes 0, 4 and 5, its general heap) are made
/// with flags 0x183 and protection 0x22004; buffers with cpu_kind 2 or 3
/// are allocated from them.
const GPU_COHERENT: u32 = 0x2_0000;

/// The reservations whose protection carries [`GPU_COHERENT`].
static COHERENT: RangeSet<HEAP_INLINE> = RangeSet::new();

/// Whether all of `[at, at + len)` lies in one reservation labelled GPU
/// coherent; a `len` of 0 asks about the byte at `at`.
#[inline]
pub(crate) fn in_coherent(at: usize, len: usize) -> bool {
    COHERENT.contains(at, len)
}

/// A reservation of `[base, base + len)` with protection `protect`: noted
/// if it is labelled GPU coherent.
fn coherent(base: usize, len: usize, protect: u32) {
    if protect & GPU_COHERENT == 0 {
        return;
    }
    COHERENT.add(base, len);
}

/// The title's heaps committed at their reservation: the write-combined
/// heap and the coherent heaps, each made by one call that reserves and
/// commits it read-write (memtype 2,
/// and memtypes 0, 4 and 5, "commit 2 MB"). The runtime answers such a call
/// with plain committed memory and maps no view into it, the title has no
/// call that changes a protection, and it frees them only as it ends: their
/// bytes are readable for the run (`crate::safecopy::read`). The
/// write-combined heap committed as it is used (`crate::wcdemand`) stays
/// one of them: a read outside a live allocation commits its page.
static COMMITTED: RangeSet<HEAP_INLINE> = RangeSet::new();

/// Whether all of `[at, at + len)` lies in one of the title's heaps
/// committed at their reservation; a `len` of 0 asks about the byte at
/// `at`.
#[inline]
pub(crate) fn in_committed_heap(at: usize, len: usize) -> bool {
    COMMITTED.contains(at, len)
}

/// A reservation of `[base, base + len)` with these arguments: noted if it
/// is the write-combined heap's or one labelled GPU coherent, and the call
/// commits it readable and writable.
fn committed_heap(base: usize, len: usize, kind: u32, flags: u64, protect: u32) {
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_READWRITE: u32 = 4;
    let heap = (kind, flags, protect) == WC_HEAP || protect & GPU_COHERENT != 0;
    if !heap || kind & MEM_COMMIT == 0 || protect & 0xff != PAGE_READWRITE {
        return;
    }
    COMMITTED.add(base, len);
}

/// Whether all of `[at, at + len)` is memory the GPU owns;
/// a `len` of 0 asks about the byte at `at`.
pub(crate) fn owned(at: usize, len: usize) -> bool {
    if !ANY_OWNED.load(Relaxed) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    owned_map().range(..=at).next_back().is_some_and(|(_, v)| end <= v.0)
}

/// Whether any of `[at, at + len)` is memory the GPU owns.
pub(crate) fn touches_owned(at: usize, len: usize) -> bool {
    if !ANY_OWNED.load(Relaxed) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    meeting(&owned_map(), at, end).next().is_some()
}

/// Whether any of `[at, at + len)` lies in a taken buffer
/// (`crate::wcheap`): a read of title memory there reads bytes the GPU no
/// longer keeps in it. One atomic load while no buffer is taken.
#[inline]
pub(crate) fn touches_taken(at: usize, len: usize) -> bool {
    if !ANY_TAKEN.load(Acquire) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    meeting(&owned_map(), at, end).any(|r| r.2 == Owner::Taken)
}

/// Whether all of `[at, at + len)` lies in one taken buffer.
pub(crate) fn in_taken(at: usize, len: usize) -> bool {
    if !ANY_TAKEN.load(Acquire) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    owned_map().range(..=at).next_back().is_some_and(|(_, v)| end <= v.0 && v.1 == Owner::Taken)
}

/// The starts of the taken buffers sharing a byte with `[at, at + len)`.
pub(crate) fn taken_meeting(at: usize, len: usize) -> Vec<usize> {
    if !ANY_TAKEN.load(Acquire) {
        return Vec::new();
    }
    let end = at.saturating_add(len.max(1));
    meeting(&owned_map(), at, end).filter(|r| r.2 == Owner::Taken).map(|r| r.0).collect()
}

/// The buffer at `[start, start + len)` of the write-combined heap is the
/// GPU's from now on (`crate::wcheap`). False, and nothing changes, if any
/// of it is the GPU's already.
pub(crate) fn take(start: usize, len: usize) -> bool {
    let Some(end) = start.checked_add(len).filter(|_| len > 0) else { return false };
    let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
    if meeting(&owned, start, end).next().is_some() {
        return false;
    }
    owned.insert(start, (end, Owner::Taken));
    TAKEN_FRAME.lock().unwrap_or_else(|e| e.into_inner()).insert(start, crate::frame::current());
    TAKEN_NOW[0].fetch_add(1, Relaxed);
    TAKEN_NOW[1].fetch_add(len as u64, Relaxed);
    ANY_OWNED.store(true, Release);
    ANY_TAKEN.store(true, Release);
    true
}

/// The taken buffer at `start` is no longer the GPU's (its release, or a
/// creation that failed). False if none was taken there.
pub(crate) fn untake(start: usize) -> bool {
    let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
    let Some(&(end, Owner::Taken)) = owned.get(&start) else { return false };
    owned.remove(&start);
    TAKEN_FRAME.lock().unwrap_or_else(|e| e.into_inner()).remove(&start);
    let left = TAKEN_NOW[0].fetch_sub(1, Relaxed) - 1;
    TAKEN_NOW[1].fetch_sub((end - start) as u64, Relaxed);
    ANY_OWNED.store(!owned.is_empty(), Release);
    if left == 0 {
        ANY_TAKEN.store(false, Release);
    }
    true
}

/// Taken buffers now and their bytes.
pub(crate) fn taken_now() -> [u64; 2] {
    std::array::from_fn(|i| TAKEN_NOW[i].load(Relaxed))
}

mod pool;
#[allow(unused_imports)]
pub use pool::*;

/// The owned ranges as they change with a reservation of `[base, base +
/// len)`: added if it is the pool's, else, where we chose the address (not
/// a part of a reservation the title placed itself), cut out of the pool's
/// ranges: the pool that held those addresses was given back. Taken buffers
/// lie in the write-combined heap, which is never given back.
fn own(base: usize, len: usize, kind: u32, flags: u64, protect: u32, title_placed: bool) {
    if title_placed && (kind, flags, protect) != POOL {
        return;
    }
    let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
    let end = base + len;
    if (kind, flags, protect) == POOL {
        POOL_PLACEMENTS.fetch_add(1, Relaxed);
        let held = owned.range(..=base).next_back().is_some_and(|(_, v)| end <= v.0);
        if !held {
            // One pool at a time: the title releases the whole pool before
            // it reserves the next (a frame reset, a rebuild), so the
            // ranges of an earlier one are free addresses by now.
            let gone: Vec<(usize, usize)> =
                owned.iter().filter(|(_, v)| v.1 == Owner::Pool).map(|(&b, v)| (b, v.0)).collect();
            for (b, e) in gone {
                owned.remove(&b);
                tracing::debug!(
                    base = format_args!("{b:#x}"),
                    len = format_args!("{:#x}", e - b),
                    "alias pool: a reservation of it was given back: the title reserved its next pool"
                );
            }
            owned.insert(base, (end, Owner::Pool));
            tracing::debug!(
                base = format_args!("{base:#x}"),
                len = format_args!("{len:#x}"),
                "alias pool: its reservation (its memory is the GPU's)"
            );
        }
    } else {
        let cut: Vec<(usize, usize)> =
            meeting(&owned, base, end).filter(|r| r.2 == Owner::Pool).map(|r| (r.0, r.1)).collect();
        for (b, e) in cut {
            tracing::debug!(
                base = format_args!("{b:#x}"),
                len = format_args!("{:#x}", e - b),
                by = format_args!("{base:#x}+{len:#x}"),
                "alias pool: a reservation of it was given back: another reservation lies over it"
            );
            owned.remove(&b);
            if b < base {
                owned.insert(b, (base, Owner::Pool));
            }
            if end < e {
                owned.insert(end, (e, Owner::Pool));
            }
        }
    }
    ANY_OWNED.store(!owned.is_empty(), Relaxed);
}

/// The title reserved `[base, base + len)` with these arguments of
/// `XMemVirtualAlloc`. A reservation inside an earlier one (the parts of a
/// placeholder the title split, each with its own protection) is kept beside
/// it: an address belongs to the smallest reservation that holds it.
/// `title_placed`: the title gave the address (a part of a reservation of
/// its own), we did not choose it.
pub fn reserved(base: usize, len: usize, kind: u32, flags: u64, protect: u32, title_placed: bool) {
    if len == 0 {
        return;
    }
    RESERVED.fetch_add(1, Relaxed);
    own(base, len, kind, flags, protect, title_placed);
    wc_heap(base, len, kind, flags, protect);
    coherent(base, len, protect);
    committed_heap(base, len, kind, flags, protect);
    let mut regions = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(r) = regions.iter_mut().find(|r| r.base == base && r.len == len) {
        (r.kind, r.flags, r.protect) = (kind, flags, protect);
        return;
    }
    regions.push(Region {
        base,
        len,
        kind,
        flags,
        protect,
        counts: [const { AtomicU64::new(0) }; COUNTS],
    });
}

fn smallest(regions: &[Region], at: usize) -> Option<&Region> {
    regions.iter().filter(|r| r.base <= at && at - r.base < r.len).min_by_key(|r| r.len)
}

/// The counters of the reservation `at` lies in, and where the next border
/// of any reservation above `at` is.
fn counters(regions: &[Region], at: usize) -> (&[AtomicU64; COUNTS], usize) {
    let border = regions
        .iter()
        .flat_map(|r| [r.base, r.base + r.len])
        .filter(|&b| b > at)
        .min()
        .unwrap_or(usize::MAX);
    (smallest(regions, at).map_or(&OUTSIDE, |r| &r.counts), border)
}

/// One event at `from` with `bytes[from..to)` split at the borders of the
/// reservations.
fn count(from: usize, to: usize, event: Count, bytes: Count) {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let mut at = from;
    while at < to {
        let (c, border) = counters(&regions, at);
        if at == from {
            c[event as usize].fetch_add(1, Relaxed);
        }
        let upto = border.min(to);
        c[bytes as usize].fetch_add((upto - at) as u64, Relaxed);
        at = upto;
    }
}

/// The console's "GPU execute-read" label in a reservation's protection:
/// on the graphics heap only the transient pool carries it (R2;
/// the census line of reservation
/// 0xce90000+0x1b00000, protection 0x8404). The GPU never writes such
/// memory.
const GPU_EXECUTE_READ: u32 = 0x8000;

/// Whether all of `[at, at + len)` lies in one reservation labelled GPU
/// execute-read that is the smallest holding each of its bytes (no
/// reservation with labels of its own inside it meets the range).
pub(crate) fn in_execute_read(at: usize, len: usize) -> bool {
    let end = at.saturating_add(len.max(1));
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let Some(holder) = smallest(&regions, at) else {
        return false;
    };
    holder.protect & GPU_EXECUTE_READ != 0
        && end <= holder.base + holder.len
        && !regions.iter().any(|r| r.base > at && r.base < end && r.len < holder.len)
}

/// The base of the smallest reservation that holds `address`, 0 if none does.
#[cfg(feature = "diagnostics")]
pub(crate) fn base_of(address: usize) -> usize {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    regions
        .iter()
        .filter(|r| r.base <= address && address - r.base < r.len)
        .min_by_key(|r| r.len)
        .map_or(0, |r| r.base)
}

/// The reservation at `base` (as [`base_of`] gives it) in words: its range
/// and what it is, by the class the layer knows it as, else by its labels.
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(base: usize) -> String {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let Some(r) = regions.iter().filter(|r| r.base == base).min_by_key(|r| r.len) else {
        return "memory in no reservation".to_owned();
    };
    let class = if in_wc_heap(r.base, r.len) {
        "the write-combined heap".to_owned()
    } else if owned(r.base, r.len) {
        "the alias pool".to_owned()
    } else {
        format!("flags {:#x}, protection {:#x}: {}", r.flags, r.protect, words(r.flags, r.protect))
    };
    format!("reservation {:#x}+{:#x} ({class})", r.base, r.len)
}

/// A refresh of a host copy was asked about title memory `[from, from + len)`
/// and took `us`. The time goes to the reservation the range starts in.
pub(crate) fn refreshed(from: usize, len: usize, us: u64) {
    count(from, from + len, Count::Refreshes, Count::Asked);
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    counters(&regions, from).0[Count::RefreshUs as usize].fetch_add(us, Relaxed);
}

/// Title memory `[from, to)` was read into a buffer's host copy.
pub(crate) fn read(from: usize, to: usize) {
    count(from, to, Count::Reads, Count::Read);
}

/// Title memory `[from, to)` is read into a buffer's host copy for this
/// reason (counted beside [`read`]; what no caller gives a reason for shows
/// as the difference).
pub(crate) fn why(from: usize, to: usize, why: Why) {
    #[cfg(feature = "diagnostics")]
    crate::finals::reading(match why {
        Why::First | Why::Written | Why::Unwatched => crate::finals::Reader::Refresh,
        Why::BySize => crate::finals::Reader::BySize,
        Why::Final => crate::finals::Reader::Once,
    });
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let mut at = from;
    while at < to {
        let (c, border) = counters(&regions, at);
        let upto = border.min(to);
        c[Count::Why as usize + why as usize].fetch_add((upto - at) as u64, Relaxed);
        at = upto;
    }
}

/// A refresh that starts at `from` spent `us` asking which pages were
/// written.
pub(crate) fn asked(from: usize, us: u64) {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    counters(&regions, from).0[Count::AskUs as usize].fetch_add(us, Relaxed);
}

/// Reservations told since the start ([`reserved`]): what a list taken
/// from [`with_flags`] is as old as.
static RESERVED: AtomicU64 = AtomicU64::new(0);

/// The count of reservations told so far.
pub(crate) fn told() -> u64 {
    RESERVED.load(Relaxed)
}

/// The reservations made with these XMem flags, as (base, bytes).
pub(crate) fn with_flags(flags: u64) -> Vec<(usize, usize)> {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    regions.iter().filter(|r| r.flags == flags).map(|r| (r.base, r.len)).collect()
}

/// The flags of the title's reservations that make up its graphics heap.
const GRAPHICS_HEAP: u64 = 0x27;

/// Whether `[at, end)` lies in the title's graphics heap.
pub(crate) fn in_graphics_heap(at: usize, end: usize) -> bool {
    let mut regions = with_flags(GRAPHICS_HEAP);
    regions.sort_unstable();
    let mut reached = at;
    for (base, len) in regions {
        if base <= reached && base + len > reached {
            reached = base + len;
        }
    }
    reached >= end
}

/// The title's graphics heap as runs of addresses `[start, end)`, in
/// order, reservations that touch joined: its transient pool and its frame
/// heaps, with the pools and record regions beside them.
/// The title hands memory there out anew
/// every frame; the reservations themselves stand for the run.
pub(crate) fn graphics_heap() -> Vec<(u64, u64)> {
    let mut regions = with_flags(GRAPHICS_HEAP);
    regions.sort_unstable();
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for (base, len) in regions {
        let (start, end) = (base as u64, (base + len) as u64);
        match runs.last_mut() {
            Some(run) if start <= run.1 => run.1 = run.1.max(end),
            _ => runs.push((start, end)),
        }
    }
    runs
}

/// `len` bytes at `from` were read by one of the two functions every read
/// of title memory goes through (`crate::host::copy_mapped`, `read_into`).
pub(crate) fn read_any(from: usize, len: usize) {
    count(from, from + len, Count::AllReads, Count::AllRead);
    #[cfg(feature = "diagnostics")]
    crate::finals::read(from, len);
}

/// Title memory `[from, from + len)` was compared with what shaders left in
/// its host copy after a submission, and `written` bytes of it put back.
pub(crate) fn compared(from: usize, len: usize, written: usize) {
    count(from, from + len, Count::Compares, Count::Compared);
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    counters(&regions, from).0[Count::WrittenBack as usize].fetch_add(written as u64, Relaxed);
}

/// A refresh of a host copy of memory the GPU owns was
/// asked for `[from, from + len)` and not made.
pub(crate) fn kept(from: usize, len: usize) {
    count(from, from + len, Count::Kept, Count::KeptBytes);
}

/// Shaders of a list may write `[from, from + len)` of
/// a host copy of memory the GPU owns; nothing is snapshotted, compared or
/// put back.
pub(crate) fn unbacked(from: usize, len: usize) {
    count(from, from + len, Count::Unbacked, Count::UnbackedBytes);
}

/// A GPU copy of the title's of `len` bytes from `src`
/// to `dst` was done on the card between host copies; counted where the
/// side the GPU owns is (the destination if both are).
pub(crate) fn on_card(dst: usize, src: usize, len: usize) {
    let at = if owned(dst, len) { dst } else { src };
    count(at, at + len, Count::OnCard, Count::OnCardBytes);
}

/// A copy done in title memory writes `[to, to + len)`.
pub(crate) fn into(to: usize, len: usize) {
    if !touches_owned(to, len) {
        return;
    }
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let mut at = to;
    while at < to + len {
        let (c, border) = counters(&regions, at);
        let upto = border.min(to + len);
        // (Only where the GPU owns the memory: the line is the pool's.)
        if owned(at, 1) {
            c[Count::Into as usize].fetch_add((upto - at) as u64, Relaxed);
        }
        at = upto;
    }
}

mod refusals;
#[allow(unused_imports)]
pub use refusals::*;

mod report;
#[allow(unused_imports)]
pub use report::*;

#[cfg(test)]
mod tests;

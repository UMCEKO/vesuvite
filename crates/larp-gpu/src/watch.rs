//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`larp-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! A system call writing into a guarded block fails (none is known to).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, RwLock};

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
#[cfg(windows)]
const PROT_RO: u32 = windows_sys::Win32::System::Memory::PAGE_READONLY;
#[cfg(windows)]
const PROT_RW: u32 = windows_sys::Win32::System::Memory::PAGE_READWRITE;
#[cfg(target_os = "linux")]
const PROT_RO: u32 = libc::PROT_READ as u32;
#[cfg(target_os = "linux")]
const PROT_RW: u32 = (libc::PROT_READ | libc::PROT_WRITE) as u32;

/// The kernel's page, the unit of its answers.
#[cfg(windows)]
const KERNEL_PAGE: usize = 4096;

struct Journal {
    /// Numbers the askings; 0 is "never".
    asked: u64,
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// Room for the kernel's answer.
    #[cfg(windows)]
    found: Vec<usize>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
}

static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    asked: 0,
    written: BTreeMap::new(),
    #[cfg(windows)]
    found: Vec::new(),
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
});

/// Mirrors `Journal::kept` so callers can skip redundant `ask_ahead` /
/// `ask_ahead_done` work without acquiring `GUARDS` or `JOURNAL`.
static KEPT: AtomicBool = AtomicBool::new(false);

/// Whether a submission-wide `ask_once` is currently active.
pub(crate) fn kept() -> bool {
    KEPT.load(Ordering::Acquire)
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in one run). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    if kept() {
        return;
    }
    let _zone = larp_tracy::zone!("write watch: ask ahead");
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1)
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    // Known views would fail the asking of every run they are in: left to
    // `writes`, which guards them.
    if has_mprotect_guards() {
        let g = guards();
        let before = pieces.len();
        pieces.retain(|p| !known_view(&g, p.0));
        for _ in pieces.len()..before {
            crate::vmcalls::spared();
        }
    }
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    let mut j = journal_write();
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if j.kept {
        return;
    }
    let j = &mut *j;
    j.asked += 1;
    j.ahead_asked = j.asked;
    j.ahead.clear();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        ask_run(j, &pieces[i..k]);
        i = k;
    }
    #[cfg(feature = "diagnostics")]
    calls::covering(&j.ahead, ranges);
    normalize_ahead(&mut j.ahead);
}

/// Sorts and merges overlapping or adjacent `[first, last)` page runs in
/// `ahead` so `ahead_covers` can answer queries in O(log K) via binary search.
/// Merging is sound because every run in `ahead` was queried under the same
/// `Journal::ahead_asked` timestamp, so the union of `ahead` is the exact set
/// of pages whose `Journal::written` entries are current for `ahead_asked`.
fn normalize_ahead(ahead: &mut Vec<(usize, usize)>) {
    if ahead.len() <= 1 {
        return;
    }
    ahead.sort_unstable();
    let mut write = 0usize;
    for read in 1..ahead.len() {
        let (start, end) = ahead[read];
        if start <= ahead[write].1 {
            ahead[write].1 = ahead[write].1.max(end);
        } else {
            write += 1;
            ahead[write] = (start, end);
        }
    }
    ahead.truncate(write + 1);
}

/// Inserts `[first, last)` into an already-normalized (sorted, disjoint,
/// non-adjacent) `ahead` vector, merging any overlapping or adjacent runs in
/// place so `ahead_covers` remains valid immediately after every insert.
fn insert_ahead_run(ahead: &mut Vec<(usize, usize)>, mut first: usize, mut last: usize) {
    if first >= last {
        return;
    }
    // First index whose end >= first (could overlap or touch on the left).
    let lo = ahead.partition_point(|&(_, b)| b < first);
    let mut hi = lo;
    while hi < ahead.len() && ahead[hi].0 <= last {
        first = first.min(ahead[hi].0);
        last = last.max(ahead[hi].1);
        hi += 1;
    }
    if lo == hi {
        ahead.insert(lo, (first, last));
    } else {
        ahead[lo] = (first, last);
        if hi > lo + 1 {
            ahead.drain(lo + 1..hi);
        }
    }
}

/// Whether the normalized (sorted, disjoint) page runs in `ahead` cover
/// `[first, last)`.
#[inline]
fn ahead_covers(ahead: &[(usize, usize)], first: usize, last: usize) -> bool {
    let i = ahead.partition_point(|&(a, _)| a <= first);
    i > 0 && first <= last && last <= ahead[i - 1].1
}

/// Asks about any non-view byte ranges in `ranges` not yet covered by `ahead`
/// (already normalized), merging each successful ask into `ahead` immediately
/// so later ranges covered by the union of earlier asks in the same batch do
/// not trigger redundant kernel calls. Returns the raw `(first, last)` page
/// pairs passed to `ask` for `calls::covering` diagnostics.
fn ask_once_uncovered(
    ahead: &mut Vec<(usize, usize)>,
    ranges: &[(usize, usize)],
    mut is_known_view: impl FnMut(usize) -> bool,
    mut ask: impl FnMut(usize, usize) -> bool,
) -> Vec<(usize, usize)> {
    let mut added = Vec::new();
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if ahead_covers(ahead, first, last) {
            continue;
        }
        if is_known_view(first) {
            continue;
        }
        if ask(first, last) {
            added.push((first, last));
            insert_ahead_run(ahead, first, last);
        }
    }
    added
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in one run the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    if kept() {
        return;
    }
    let mut j = journal_write();
    if !j.kept {
        j.ahead.clear();
    }
}

/// A submission asks the kernel once, before its first refresh, about
/// every range its lists refresh: asks about `ranges` as [`ask_ahead`]
/// does, and lets that asking stand until [`ask_once_end`].
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. The journal answers all of them from one asking made when
/// the submission starts (one run, with card buffers: 375-450 ms a frame
/// against 573-647, the picture unchanged over four minutes).
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    let _zone = larp_tracy::zone!("write watch: one asking");
    ask_once_end();
    ask_ahead(ranges);
    let mut j = journal_write();
    let j = &mut *j;
    if j.ahead.is_empty() {
        // `ask_ahead` asked nothing (fewer than two ranges).
        j.asked += 1;
        j.ahead_asked = j.asked;
    }
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (one run: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    let mut ahead = std::mem::take(&mut j.ahead);
    let added = ask_once_uncovered(
        &mut ahead,
        ranges,
        |first| {
            if has_mprotect_guards() && known_view(&guards(), first) {
                crate::vmcalls::spared();
                true
            } else {
                false
            }
        },
        |first, last| ask_kernel(j, first, last),
    );
    j.ahead = ahead;
    #[cfg(feature = "diagnostics")]
    if !added.is_empty() {
        calls::covering(&added, ranges);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = added;
    j.kept = !j.ahead.is_empty();
    KEPT.store(j.kept, Ordering::Release);
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    if !kept() {
        return;
    }
    let mut j = journal_write();
    if j.kept {
        j.kept = false;
        KEPT.store(false, Ordering::Release);
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    if !kept() || len == 0 {
        return;
    }
    let mut j = journal_write();
    if !j.kept {
        return;
    }
    j.asked += 1;
    let now = j.asked;
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.written.insert(page, now);
    }
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`].
fn ask_run(j: &mut Journal, pieces: &[(usize, usize)]) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if ask_kernel(j, first, last) {
        j.ahead.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(j, a);
    ask_run(j, b);
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal under the ahead asking; false (and nothing changed)
/// if the range is not write-watched memory of one reservation.
#[cfg(windows)]
fn ask_kernel(j: &mut Journal, first: usize, last: usize) -> bool {
    let _zone = larp_tracy::zone!("write watch: GetWriteWatch over the asked run");
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the answer buffer holds `count` entries.
    let failed = crate::vmcalls::timed(
        || unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                j.found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        },
        |r| if *r == 0 { crate::vmcalls::Vm::Watch } else { crate::vmcalls::Vm::WatchFailed },
    ) != 0;
    #[cfg(feature = "diagnostics")]
    calls::note(0, first, last, failed);
    if failed {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    let now = j.ahead_asked;
    let Journal { found, written, .. } = j;
    let mut last_page = usize::MAX;
    for &at in &found[..count] {
        let page = at / PAGE;
        if page != last_page {
            last_page = page;
            written.insert(page, now);
        }
    }
    true
}

#[cfg(target_os = "linux")]
fn ask_kernel(j: &mut Journal, first: usize, last: usize) -> bool {
    let Some(pm) = pagemap::backend() else {
        return false;
    };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let res = pm.scan_for_ask_kernel(first, last);
    #[cfg(feature = "diagnostics")]
    calls::note(0, first, last, res.is_err());
    let (dirty, ok) = match res {
        Ok(dirty) => (dirty, true),
        Err(dirty) => (dirty, false),
    };
    let now = j.ahead_asked;
    for page in dirty {
        j.written.entry(page).and_modify(|s| *s = (*s).max(now)).or_insert(now);
    }
    if !ok {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    true
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal_read();
    ahead_covers(&j.ahead, first, last)
        .then(|| (j.ahead_asked, j.written.range(first..last).map(|(&p, &w)| (p, w)).collect()))
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is neither write-watched nor
/// view memory, which is guarded.
pub(crate) fn writes(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let _zone = larp_tracy::zone_fine!("write watch: writes in a range");
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // Fast read-only path: when asked ahead for the submission, parallel
    // refresh threads share the journal without serializing on a mutex.
    {
        let j = journal_read();
        if ahead_covers(&j.ahead, first, last) {
            return Some((
                j.ahead_asked,
                j.written
                    .range(first..last)
                    .map(|(&p, &w)| (p, w))
                    .collect(),
            ));
        }
    }
    #[cfg(target_os = "linux")]
    {
        writes_linux(first, last)
    }
    #[cfg(windows)]
    {
        let mut j = journal_write();
        let j = &mut *j;
        // Re-check after acquiring the write lock.
        if ahead_covers(&j.ahead, first, last) {
            return Some((
                j.ahead_asked,
                j.written
                    .range(first..last)
                    .map(|(&p, &w)| (p, w))
                    .collect(),
            ));
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let (mut count, failed) = {
            use windows_sys::Win32::System::Memory::GetWriteWatch;
            const WRITE_WATCH_FLAG_RESET: u32 = 1;
            let mut count = (last - first) * PAGE / KERNEL_PAGE;
            j.found.resize(count.max(j.found.len()), 0);
            let mut granularity = 0;
            let view = known_view(&guards(), first);
            if view {
                crate::vmcalls::spared();
            }
            let failed = view
                || crate::vmcalls::timed(
                    || unsafe {
                        GetWriteWatch(
                            WRITE_WATCH_FLAG_RESET,
                            (first * PAGE) as *const _,
                            (last - first) * PAGE,
                            j.found.as_mut_ptr().cast(),
                            &mut count,
                            &mut granularity,
                        )
                    },
                    |r| if *r == 0 { crate::vmcalls::Vm::Watch } else { crate::vmcalls::Vm::WatchFailed },
                ) != 0;
            #[cfg(feature = "diagnostics")]
            if !view {
                calls::note(1, first, last, failed);
                calls::covered(first, last, start, end);
            }
            (count, failed)
        };
        let guarded = if failed {
            count = 0;
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let written = guard(first * PAGE, last * PAGE);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardUs, guarding.elapsed().as_micros() as u64);
            written?
        } else {
            Vec::new()
        };
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::Watches, 1);
            add(C::WatchUs, started.elapsed().as_micros() as u64);
            slow(started.elapsed().as_micros() as u64);
        }
        j.asked += 1;
        let now = j.asked;
        let Journal { found, written, .. } = j;
        let mut last_page = usize::MAX;
        for &at in &found[..count] {
            let page = at / PAGE;
            if page != last_page {
                last_page = page;
                written.insert(page, now);
            }
        }
        for page in guarded {
            written.insert(page, now);
        }
        Some((
            now,
            written
                .range(first..last)
                .map(|(&p, &w)| (p, w))
                .collect(),
        ))
    }
}

#[cfg(target_os = "linux")]
static PENDING_JOURNAL: AtomicBool = AtomicBool::new(false);

#[cfg(target_os = "linux")]
fn writes_linux(first: usize, last: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let pm = pagemap::backend();
    if let Some(pm) = pm {
        pm.scan_range_to_pending(first, last);
    } else {
        #[cfg(feature = "diagnostics")]
        let guarding = std::time::Instant::now();
        // Run guard() and its mprotect syscalls without holding the JOURNAL write lock.
        guard(first * PAGE, last * PAGE)?;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GuardUs, guarding.elapsed().as_micros() as u64);
    }
    let any_pending = || {
        pagemap::PENDING_PAGEMAP.load(Ordering::Acquire) || PENDING_JOURNAL.load(Ordering::Acquire)
    };
    if !any_pending() {
        let j = journal_read();
        if j.asked > 0 && !any_pending() {
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::Watches, 1);
                add(C::WatchUs, started.elapsed().as_micros() as u64);
                slow(started.elapsed().as_micros() as u64);
            }
            return Some((
                j.asked,
                j.written
                    .range(first..last)
                    .map(|(&p, &w)| (p, w))
                    .collect(),
            ));
        }
    }
    let mut j = journal_write();
    let j = &mut *j;
    if ahead_covers(&j.ahead, first, last) {
        return Some((
            j.ahead_asked,
            j.written
                .range(first..last)
                .map(|(&p, &w)| (p, w))
                .collect(),
        ));
    }
    let mut pending = if let Some(pm) = pm
        && pagemap::PENDING_PAGEMAP.load(Ordering::Acquire)
    {
        pm.drain_pending()
    } else {
        Vec::new()
    };
    // Drain dirty pages recorded under GUARDS while keeping canonical JOURNAL -> GUARDS lock order.
    if PENDING_JOURNAL.load(Ordering::Acquire) {
        let mut g = guards();
        PENDING_JOURNAL.store(false, Ordering::Release);
        pending.extend(std::mem::take(&mut g.pending_journal));
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    j.asked += 1;
    let now = j.asked;
    for page in pending {
        j.written.insert(page, now);
    }
    Some((
        now,
        j.written
            .range(first..last)
            .map(|(&p, &w)| (p, w))
            .collect(),
    ))
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

struct Guards {
    /// Blocks we made read-only.
    protected: BTreeSet<usize>,
    /// Of those, the ones not written since a copy took them.
    clean: BTreeSet<usize>,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: BTreeSet<usize>,
    /// Other addresses of guarded blocks' bytes, made read-only with them:
    /// alias block → the guarded blocks whose bytes it shows. The title
    /// maps some physical pages twice and writes them through the other
    /// address (Bink decodes its video planes 0x600000000 below the
    /// textures the GPU samples); guarding only the texture's address saw
    /// none of those writes, and the planes changed only at the hash every
    /// eighth frame (three decode slots shown in turn, two of them stale).
    alias: BTreeMap<usize, BTreeSet<usize>>,
    /// Guarded block → its alias blocks (the reverse of `alias`).
    alias_of: BTreeMap<usize, BTreeSet<usize>>,
    /// Blocks found to be view memory by a guarding,
    /// kept until the runtime maps or unmaps them ([`title_memory_remapped`]).
    views: BTreeSet<usize>,
    /// When each guarded block was last made read-only, kept only with
    /// [`hot`] on: a write fault soon after makes the block hot.
    guarded_at: BTreeMap<usize, std::time::Instant>,
    /// Hot blocks → until when they rest unguarded ([`hot`]).
    hot: BTreeMap<usize, std::time::Instant>,
    #[cfg(target_os = "linux")]
    pending_journal: Vec<usize>,
}

/// How long a block the title writes again soon after it was guarded is
/// left open (`LARP_GUARD_HOT=<ms>`; 20 under Wine unless set, off
/// elsewhere; `0`: off). Ported from the Darner fork (`DARNER_GUARD_HOT`,
/// commit de5c6f678): a write fault that opens a block within that time of
/// its guarding makes it rest that long unguarded. Meanwhile every
/// guarding of a range holding it reports it written (it is not clean), so
/// its copy takes it at every refresh: no write is missed, with no fault and
/// no change of protection. Under Wine both cost far more than on Windows
/// (a fault is a signal, and each protection change waits for Wine's one
/// lock over the address space); the prologue's streaming makes thousands a
/// second. Measured there (RTX 5070 Ti, Proton): frames over 70 ms 331 ->
/// 286 with 20 ms, the frame rate after it unchanged; 50 ms cut as many
/// but cost 1.4 fps.
fn hot() -> Option<std::time::Duration> {
    static HOT: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *HOT.get_or_init(|| {
        let given = std::env::var("LARP_GUARD_HOT").ok();
        let keep = parse_hot_duration(given.as_deref());
        tracing::info!(ms = keep.map_or(0.0, |d| d.as_secs_f64() * 1000.0), "guards: hot blocks rest unguarded");
        keep
    })
}

fn hot_default_ms() -> f64 {
    #[cfg(target_os = "linux")]
    {
        20.0
    }
    #[cfg(not(target_os = "linux"))]
    {
        if crate::host::on_wine() { 20.0 } else { 0.0 }
    }
}

fn parse_hot_duration(given: Option<&str>) -> Option<std::time::Duration> {
    let ms = given
        .and_then(|v| v.trim().parse::<f64>().ok())
        .unwrap_or_else(hot_default_ms);
    (ms > 0.0 && ms.is_finite()).then(|| std::time::Duration::from_secs_f64(ms.min(10_000.0) / 1000.0))
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: BTreeSet::new(),
    clean: BTreeSet::new(),
    absent: BTreeSet::new(),
    alias: BTreeMap::new(),
    alias_of: BTreeMap::new(),
    views: BTreeSet::new(),
    guarded_at: BTreeMap::new(),
    hot: BTreeMap::new(),
    #[cfg(target_os = "linux")]
    pending_journal: Vec::new(),
});

// The other addresses of a guarded block's bytes. The title shows some
// physical pages at more than one address and writes them through one the
// copy did not take (see [`Guards::alias`]); the runtime's own writes into
// physical pages are told at every address they show at (`larp-hle`
// xmem `written`), so only the title's threads' writes are in question.
// Every other address of a guarded block is made read-only too, and a
// write through one faults and marks the block written
// ([`protect_aliases`]): one more protection change per alias when the
// block is guarded, and per alias when it is written.

/// A page shown at more addresses than this is guarded at the address a
/// copy took alone (the fork larp-amd's bound, c6dc4d8c:
/// the title shows one page wherever it has nothing, at thousands of
/// addresses, and guarding all of them would be thousands of protection
/// changes for a page nothing writes).
pub(crate) const MANY_VIEWS: usize = 64;

/// Diagnostics, since the start: blocks found to have other views when
/// they were guarded (those views were made read-only), guarded blocks
/// noted written because a view of their bytes was mapped
/// ([`views_mapped`]), and pages left to one view because they have more
/// than [`MANY_VIEWS`].
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

mod faults;
#[allow(unused_imports)]
pub use faults::*;

mod protect;
#[allow(unused_imports)]
pub use protect::*;

mod writes;
#[allow(unused_imports)]
pub use writes::*;

mod handler;
#[allow(unused_imports)]
pub use handler::*;

mod procmaps;
#[allow(unused_imports)]
pub use procmaps::*;

#[cfg(target_os = "linux")]
mod pagemap_sys;
#[cfg(target_os = "linux")]
mod pagemap;

/// Diagnostics: every call of the kernel's write watch by the page range it
/// asked about, so the calls a report counts are named: each range by the
/// host copies' spans asked in it and the creation each lies in.
#[cfg(feature = "diagnostics")]
pub(crate) mod calls;

#[cfg(test)]
mod tests;

#[cfg(all(test, target_os = "linux"))]
mod pagemap_tests;

#[allow(unused_imports)]
use super::*;

#[cfg(target_os = "linux")]
pub(super) static HAS_MPROTECT_GUARDS: AtomicBool = AtomicBool::new(false);

#[inline]
pub(super) fn has_mprotect_guards() -> bool {
    #[cfg(target_os = "linux")]
    {
        HAS_MPROTECT_GUARDS.load(Ordering::Acquire) || pagemap::backend().is_none()
    }
    #[cfg(not(target_os = "linux"))]
    {
        true
    }
}

/// Whether block `block` is known view memory: memory found to be a view
/// stays known as one until the runtime changes its mapping.
///
/// Physical-page views cannot be write-watched, so every asking of the
/// kernel about one fails, and a failing asking costs as much as one that
/// answers: under Wine it waits for the lock over the process's memory map,
/// which the title's changes of mapping hold (about a millisecond each in
/// the world, `crate::vmcalls`). A texture in view memory was asked about
/// twice before its guards were looked at (`texture.rs`: `writes(.., false)`
/// then `writes(.., true)`), at every submission that samples it; a
/// submission's one asking split runs holding a view in halves until they
/// failed alone. So a range whose first block is a known view
/// goes straight to the guards (or is answered "not write-watched"), and is
/// left out of the askings ahead; nothing else changes: the guards decide
/// what was written, as they did after the failing askings.
///
/// What is known: blocks a guarding took as a view (by the guards' own
/// notes, or `is_view`), and blocks the guards hold read-only or absent.
/// What forgets: [`title_memory_remapped`] over the block. If a block known
/// as a view became write-watched memory without the runtime telling us, it
/// is guarded instead of watched: writes by the title's threads still fault
/// and are noted, and the kernel's are opened by [`kernel_write_begins`].
pub(super) fn known_view(g: &Guards, block: usize) -> bool {
    g.views.contains(&block) || g.protected.contains(&block) || g.absent.contains(&block)
}

pub(super) fn guards() -> std::sync::MutexGuard<'static, Guards> {
    locked(&GUARDS, 0)
}

/// The write-watch journal, shared read lock taken.
pub(super) fn journal_read() -> std::sync::RwLockReadGuard<'static, Journal> {
    let g = match JOURNAL.try_read() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let _noted = crate::stall::doing(crate::stall::Doing::JournalLock, 0);
            let g = JOURNAL.read().unwrap_or_else(|e| e.into_inner());
            let us = started.elapsed().as_micros() as u64;
            LOCK_WAITS[1].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
            if us >= 100 {
                LOCK_WAITS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            g
        }
    };
    crate::stall::took(1);
    g
}

/// The write-watch journal, exclusive write lock taken.
pub(super) fn journal_write() -> std::sync::RwLockWriteGuard<'static, Journal> {
    let g = match JOURNAL.try_write() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let _noted = crate::stall::doing(crate::stall::Doing::JournalLock, 0);
            let g = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
            let us = started.elapsed().as_micros() as u64;
            LOCK_WAITS[1].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
            if us >= 100 {
                LOCK_WAITS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            g
        }
    };
    crate::stall::took(1);
    g
}

/// Diagnostics, since the last frame-rate line: the time threads waited
/// for the guards' lock and the journal's (microseconds), and the waits of
/// 100 us or more.
pub(crate) static LOCK_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `lock`'s guard, the wait counted in [`LOCK_WAITS`] (`which`: 0 the
/// guards, 1 the journal) when it is not free at once.
pub(super) fn locked<T>(lock: &'static Mutex<T>, which: usize) -> std::sync::MutexGuard<'static, T> {
    let g = match lock.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let what = if which == 0 { crate::stall::Doing::GuardsLock } else { crate::stall::Doing::JournalLock };
            let _noted = crate::stall::doing(what, 0);
            let g = lock.lock().unwrap_or_else(|e| e.into_inner());
            let us = started.elapsed().as_micros() as u64;
            LOCK_WAITS[which].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
            if us >= 100 {
                LOCK_WAITS[2 + which].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            g
        }
    };
    crate::stall::took(which);
    g
}

/// For [`crate::stall`]: whether the guards' lock and the journal's are
/// held now, and what can be seen without waiting (reads in place and
/// changes of mapping).
pub(crate) fn locks_state() -> (bool, bool, String) {
    let mut text = String::new();
    let guards_held = matches!(GUARDS.try_lock(), Err(std::sync::TryLockError::WouldBlock));
    let journal_held = matches!(JOURNAL.try_write(), Err(std::sync::TryLockError::WouldBlock));
    match SPANS.try_lock() {
        Ok(s) => {
            text += &format!(
                "reads in place {} (first {:x?}), changes of mapping {:x?}, threads waiting {}",
                s.reads.len(),
                s.reads.iter().take(6).collect::<Vec<_>>(),
                s.changes.iter().take(6).collect::<Vec<_>>(),
                s.waiting
            );
        }
        Err(_) => text += "the spans' lock held",
    }
    (guards_held, journal_held, text)
}

/// First block in `[first, last)` absent from `set`, or `last` if every block
/// in `[first, last)` is present. Allocates nothing and stops at the first gap.
#[inline]
pub(super) fn first_missing(set: &BTreeSet<usize>, first: usize, last: usize) -> usize {
    if first >= last {
        return last;
    }
    let mut expected = first;
    for &b in set.range(first..last) {
        if b != expected {
            break;
        }
        expected += 1;
    }
    expected
}

/// Maximal contiguous runs `[d_start, d_end)` of blocks in `[first, last)`
/// that are absent from `set`. Returns an empty `Vec` (zero heap allocation)
/// when every block in `[first, last)` is present.
pub(super) fn missing_runs(set: &BTreeSet<usize>, first: usize, last: usize) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    if first >= last {
        return runs;
    }
    let mut expected = first;
    for &b in set.range(first..last) {
        if b > expected {
            runs.push((expected, b));
        }
        expected = b + 1;
    }
    if expected < last {
        runs.push((expected, last));
    }
    runs
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
pub(super) fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    let _zone = larp_tracy::zone_fine!("guards: guard a range");
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards".
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let mut g = guards();
    let mut in_views = g.views.contains(&first);
    if !in_views && !g.protected.contains(&first) && !g.absent.contains(&first) {
        drop(g);
        if !is_view(start, end) {
            return None;
        }
        install();
        g = guards();
        in_views = g.views.contains(&first);
    } else if !HANDLER_INSTALLED.load(Ordering::Acquire) {
        // Never invoke AddVectoredExceptionHandler while holding GUARDS
        // (on_write acquires GUARDS inside RtlDispatchException).
        drop(g);
        install();
        g = guards();
        in_views = g.views.contains(&first);
    }
    if !in_views {
        g.views.extend(first..last);
    }
    #[cfg(target_os = "linux")]
    HAS_MPROTECT_GUARDS.store(true, Ordering::Release);
    let written = guard_view_locked(&mut g, first, last);
    #[cfg(target_os = "linux")]
    if !written.is_empty() {
        if g.pending_journal.is_empty() {
            g.pending_journal = written;
        } else {
            g.pending_journal.extend(written);
        }
        PENDING_JOURNAL.store(true, Ordering::Release);
        return Some(Vec::new());
    }
    Some(written)
}

#[cfg(target_os = "linux")]
pub(super) fn guard_blocks_fallback(first: usize, last: usize) -> Vec<usize> {
    if first >= last {
        return Vec::new();
    }
    if !HANDLER_INSTALLED.load(Ordering::Acquire) {
        install();
    }
    let mut g = guards();
    if !g.views.contains(&first) {
        g.views.extend(first..last);
    }
    HAS_MPROTECT_GUARDS.store(true, Ordering::Release);
    guard_view_locked(&mut g, first, last)
}

/// [`guard`] for memory known to be a view, with `GUARDS` already held.
pub(super) fn guard_view_locked(g: &mut Guards, first: usize, last: usize) -> Vec<usize> {
    let _zone = larp_tracy::zone_fine!("guards: guard a view");
    let mut written = Vec::new();
    // Nearly all blocks queried per frame (~150,000) are clean: extract only
    // the missing (dirty) runs in one sequential BTree leaf scan — zero heap
    // allocation when all blocks are clean, and O(dirty runs) space & work
    // instead of cloning every clean block when a few blocks are dirty.
    let dirty_runs = missing_runs(&g.clean, first, last);
    if dirty_runs.is_empty() {
        // Nothing written, mapped or new since the range was last taken.
        return written;
    }
    let mut uncommitted_until = first;
    for (d_start, d_end) in dirty_runs {
        let mut run: Option<usize> = None;
        for block in d_start..d_end {
            let mut open = true;
            if g.absent.contains(&block) {
                // Ordinary commits need no runtime mapping notification. Reuse
                // this asking's query for the following blocks in the same region.
                if block >= uncommitted_until {
                    uncommitted_until = uncommitted_end(block);
                }
                open = block >= uncommitted_until;
                if open {
                    g.absent.remove(&block);
                }
            }
            if open {
                written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
                if g.protected.contains(&block) {
                    // Written through the runtime, still read-only.
                    g.clean.insert(block);
                    // A view of its bytes mapped since ([`views_mapped`]) is
                    // guarded now (none changes if all are read-only already).
                    protect_aliases(g, block, block + 1);
                } else if !g.hot.is_empty() && still_hot(g, block) {
                    // Resting unguarded ([`hot`]): reported written above, not
                    // made read-only.
                } else {
                    run.get_or_insert(block);
                    continue;
                }
            }
            if let Some(from) = run.take() {
                protect(g, from, block);
            }
        }
        if let Some(from) = run.take() {
            protect(g, from, d_end);
        }
    }
    written
}

/// Whether `block` rests unguarded ([`hot`]) now; a rest that ended is
/// forgotten.
pub(super) fn still_hot(g: &mut Guards, block: usize) -> bool {
    match g.hot.get(&block) {
        Some(&until) if std::time::Instant::now() < until => true,
        Some(_) => {
            g.hot.remove(&block);
            false
        }
        None => false,
    }
}

/// A title write fault opened `block` ([`install`]'s handler): if it was
/// guarded less than [`hot`]'s time ago, it rests unguarded that long.
pub(super) fn faulted(g: &mut Guards, block: usize) {
    let Some(keep) = hot() else { return };
    if let Some(at) = g.guarded_at.remove(&block) {
        let now = std::time::Instant::now();
        if now.duration_since(at) < keep {
            g.hot.insert(block, now + keep);
        }
    }
}

#[allow(unused_imports)]
use super::*;

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
pub(crate) static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Of them, copies of memory the GPU owns ([`Shadow::owned`]): how many,
/// their buffers' bytes in the card's memory, and how many are windows
/// outside buffers.
pub(super) static OWNED_LIVE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// For the reservations' lines: [`OWNED_LIVE`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn owned_copies() -> [u64; 3] {
    std::array::from_fn(|i| OWNED_LIVE[i].load(Ordering::Relaxed))
}

/// For the alias pool's line (`crate::regions::log_pool`): the copies of
/// memory the GPU owns that start in `[from, to)` and are not taken
/// buffers' ([`Shadow::owned`]), each once: its title memory (start,
/// length) and whether it is a window outside buffers. Read only.
#[cfg(feature = "diagnostics")]
pub(crate) fn owned_in(from: u64, to: u64) -> Vec<(u64, u64, bool)> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    let mut add = |s: &Arc<Shadow>| {
        if s.owned && !s.taken && !s.fed && !s.pieces && s.uploaded.is_none() && seen.insert(Arc::as_ptr(s) as usize) {
            out.push((s.start, s.len, s.window));
        }
    };
    for entry in buffers().range((from, 0)..(to, 0)) {
        if let Some(s) = &entry.1.shadow {
            add(s);
        }
    }
    for s in LOOSE.lock().unwrap_or_else(|e| e.into_inner()).range((from, 0)..(to, 0)) {
        add(s.1);
    }
    out
}

/// Of them, copies of taken buffers of the write-combined heap
/// ([`Shadow::taken`]): how many, and their buffers' bytes in the card's
/// memory.
pub(super) static TAKEN_LIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the write-combined heap's lines: [`TAKEN_LIVE`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn taken_copies() -> [u64; 2] {
    std::array::from_fn(|i| TAKEN_LIVE[i].load(Ordering::Relaxed))
}

/// Copies of buffer objects of `crate::bufobj` ([`Shadow::uploaded_copy`]): how
/// many, and their buffers' bytes in the card's memory. Not among
/// [`OWNED_LIVE`].
pub(super) static UPLOADED_LIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the buffer objects' lines: [`UPLOADED_LIVE`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn uploaded_copies() -> [u64; 2] {
    std::array::from_fn(|i| UPLOADED_LIVE[i].load(Ordering::Relaxed))
}

impl Drop for Shadow {
    fn drop(&mut self) {
        // Never counted (`Shadow::pieces`).
        if self.pieces {
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        let window = self.window;
        if self.mapped {
            MAPPED[0].fetch_sub(self.len, Ordering::Relaxed);
        }
        if self.uploaded.is_some() {
            UPLOADED_LIVE[0].fetch_sub(1, Ordering::Relaxed);
            UPLOADED_LIVE[1].fetch_sub(self.len.next_multiple_of(1 << 16), Ordering::Relaxed);
        } else if self.fed {
            // Not among the copies of memory the GPU owns.
        } else if self.owned {
            OWNED_LIVE[0].fetch_sub(1, Ordering::Relaxed);
            OWNED_LIVE[1].fetch_sub(self.len.next_multiple_of(1 << 16), Ordering::Relaxed);
            if window {
                OWNED_LIVE[2].fetch_sub(1, Ordering::Relaxed);
            }
            if self.taken {
                TAKEN_LIVE[0].fetch_sub(1, Ordering::Relaxed);
                TAKEN_LIVE[1].fetch_sub(self.len.next_multiple_of(1 << 16), Ordering::Relaxed);
            }
        } else if self.card.is_none() && !window && !self.mapped && self.len.next_multiple_of(1 << 16) < CARD_LEAST {
            SMALL[0].fetch_sub(1, Ordering::Relaxed);
        }
        if let Some(card) = &mut self.card {
            CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            let before = card.before.get_mut().unwrap_or_else(|e| e.into_inner());
            if let Some(b) = before.take() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
                #[cfg(target_os = "linux")]
                if let Some(h) = crate::host::host() {
                    h.retire_buffer(b);
                } else if let Some(backend) = crate::backend::backend() {
                    backend.destroy_buffer(b);
                }
                #[cfg(windows)]
                drop(b);
            }
            #[cfg(target_os = "linux")]
            if let Some(h) = crate::host::host() {
                h.retire_buffer(card.staging);
            } else if let Some(backend) = crate::backend::backend() {
                backend.destroy_buffer(card.staging);
            }
        }
        #[cfg(target_os = "linux")]
        {
            let retire = |buf| {
                if let Some(h) = crate::host::host() {
                    h.retire_buffer(buf);
                } else if let Some(backend) = crate::backend::backend() {
                    backend.destroy_buffer(buf);
                }
            };
            if let Some(lines) = &mut self.lines {
                for (_, buf) in lines.made.get_mut().unwrap_or_else(|e| e.into_inner()).drain(..) {
                    retire(buf);
                }
                retire(self.buffer);
                if let Some(h) = crate::host::host() {
                    h.retire_heap(lines.heap);
                } else if let Some(backend) = crate::backend::backend() {
                    backend.destroy_heap(lines.heap);
                }
            } else {
                retire(self.buffer);
            }
        }
    }
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
pub(super) fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
pub(super) fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
pub(super) static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; and the windows
/// asked for without a length (root views) and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 7] {
    let mut out = [0u64; 7];
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later. A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const EVERY_MS: u64 = 500;
    const IDLE_FRAMES: u64 = 4;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let next = NEXT.load(Ordering::Relaxed);
    if now < next || NEXT.compare_exchange(next, now + EVERY_MS, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    // With the card's memory at its target, a window whose copy is in it goes after the shortest wait.
    let vram_tight = crate::cardmem::figures().is_some_and(|f| f.used + f.reserve() >= f.target());
    let vram_idle_ms = if vram_tight { idle_ms.min(2_000) } else { idle_ms };
    let idle = |s: &Shadow| {
        let limit_ms = if s.mapped || s.card.is_some() { vram_idle_ms } else { idle_ms };
        crate::host::long_ago(s.used.load(Ordering::Relaxed), limit_ms, IDLE_FRAMES)
    };
    sweep(idle, |s| crate::host::references(&s.buffer));
}

/// What [`sweep`] does with a window: kept, let go now, or let go once `crate::memory` gives its number back.
#[derive(Debug, PartialEq, Eq)]
enum Sweep {
    Keep,
    LetGo,
    Numbered,
}

/// A window under `keys` keys whose `Arc` has `strong` holders and whose buffer `refs` references; owned ones hold their bytes alone.
fn sweep_class(strong: usize, keys: usize, refs: u32, owned: bool, idle: bool) -> Sweep {
    if !idle || owned {
        return Sweep::Keep;
    }
    if strong == keys && refs <= 1 {
        Sweep::LetGo
    } else if strong == keys + 1 {
        // The one more holder may be a numbering, whose heap runs' slots keep the buffer until they are next brought up to date.
        Sweep::Numbered
    } else {
        Sweep::Keep
    }
}

/// Whether a window whose number was given back goes, asked with `crate::memory`'s table locked and its taken copy alive: only its keys and that copy hold it, and only the `runs` heap runs that showed it keep its buffer.
fn final_ok(strong: usize, keys: usize, refs: u32, runs: u32, idle: bool) -> bool {
    idle && strong == keys + 1 && refs <= 1 + runs
}

/// Under [`LOOSE`]: moves the windows to let go now into `let_go`, and gives the numbered ones to ask `crate::memory` about, each with its keys.
fn sweep_candidates(
    map: &mut LooseMap,
    idle: impl Fn(&Shadow) -> bool,
    refs: impl Fn(&Shadow) -> u32,
    let_go: &mut Vec<Arc<Shadow>>,
) -> Vec<(usize, Vec<(u64, u64)>)> {
    let mut by_copy: std::collections::BTreeMap<usize, Vec<(u64, u64)>> = Default::default();
    for (key, s) in map.iter() {
        by_copy.entry(Arc::as_ptr(s) as usize).or_default().push(*key);
    }
    let mut candidates = Vec::new();
    for (copy, keys) in by_copy {
        let Some(s) = map.get(&keys[0]) else { continue };
        match sweep_class(Arc::strong_count(s), keys.len(), refs(s), s.owned, idle(s)) {
            Sweep::Keep => {}
            Sweep::LetGo => let_go.extend(take_keys(map, &keys)),
            Sweep::Numbered => candidates.push((copy, keys)),
        }
    }
    candidates
}

/// Under `crate::memory`'s table then [`LOOSE`]: of the `candidates` whose numbers `given` lists (with the heap runs that showed each), takes those [`final_ok`] still allows out of the table.
fn sweep_finish(
    map: &mut LooseMap,
    candidates: &[(usize, Vec<(u64, u64)>)],
    given: &[(usize, u32)],
    idle: impl Fn(&Shadow) -> bool,
    refs: impl Fn(&Shadow) -> u32,
) -> Vec<Arc<Shadow>> {
    let mut let_go = Vec::new();
    for &(copy, runs) in given {
        let Some((_, keys)) = candidates.iter().find(|(c, _)| *c == copy) else { continue };
        let same = |key: &(u64, u64)| map.get(key).is_some_and(|s| Arc::as_ptr(s) as usize == copy);
        if !keys.iter().all(same) {
            continue;
        }
        let s = &map[&keys[0]];
        if final_ok(Arc::strong_count(s), keys.len(), refs(s), runs, idle(s)) {
            let_go.extend(take_keys(map, keys));
        }
    }
    let_go
}

/// Removes a window's `keys` from the table: its copy, once.
fn take_keys(map: &mut LooseMap, keys: &[(u64, u64)]) -> Option<Arc<Shadow>> {
    keys.iter().filter_map(|key| map.remove(key)).reduce(|first, _| first)
}

/// [`let_go_idle`] past its throttle: the copies of windows let go.
fn sweep(idle: impl Fn(&Shadow) -> bool, refs: impl Fn(&Shadow) -> u32) -> usize {
    let mut let_go = Vec::new();
    // Phase 1, under LOOSE: `loose` hands a copy out under the same lock, so none is handed out in between.
    let candidates = {
        let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return 0;
        }
        sweep_candidates(&mut map, &idle, &refs, &mut let_go)
    };
    // LOOSE let go: the lock order is MEMORY -> LOOSE, so MEMORY is never taken under LOOSE.
    if !candidates.is_empty() {
        let counts: Vec<(usize, usize)> = candidates.iter().map(|(copy, keys)| (*copy, keys.len())).collect();
        // Phases 2 and 3 as one, MEMORY -> LOOSE: no run's slot is nulled between counting the runs and reading the references.
        let finished = crate::memory::give_back_shadows_with(&counts, |given| {
            let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
            sweep_finish(&mut map, &candidates, given, &idle, &refs)
        });
        let_go.extend(finished.into_iter().flatten());
    }
    let went = let_go.len();
    if went != 0 {
        let bytes = let_go.iter().map(|s| s.len).sum::<u64>();
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in let_go {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Dropped by the reaper once in-flight submissions complete: a numbered window's heap slots may still view it.
        crate::host::retire_release(shadow.len as usize, shadow);
    }
    went
}

/// Runs `f` with [`LOOSE`] held, for lock-order tests.
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn with_loose_for_test<R>(f: impl FnOnce() -> R) -> R {
    let _map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    f()
}

/// [`let_go_idle`] without its throttle, with `idle` deciding which windows nothing asked for lately: the copies let go.
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn let_go_idle_for_test(idle: impl Fn(&Shadow) -> bool) -> usize {
    sweep(idle, |s| crate::host::references(&s.buffer))
}

/// A window of `len` bytes from `start` put in [`LOOSE`]: the table's `Arc` and the one returned hold it.
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn loose_window_for_test(start: u64, len: u64) -> Arc<Shadow> {
    let s = window_for_test(start, len);
    LOOSE.lock().unwrap_or_else(|e| e.into_inner()).insert((start, len), s.clone());
    s
}

/// A window of `len` bytes from `start` that no table holds.
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn window_for_test(start: u64, len: u64) -> Arc<Shadow> {
    Arc::new(Shadow::new(larp_gpu_abi::BufferId::from_parts(0x5eed, 0x7e57), std::ptr::null_mut(), 0, start, len))
}

/// Of windows outside buffers, each given as its copy (the `Arc`'s
/// address), its bytes, the holders of the `Arc` and the references on its
/// host buffer, each copy once: how many there are and their bytes; those
/// something holds beside their table (a list not yet reset, a pass over
/// the heap, a numbering of `crate::memory`) and their bytes; those a view
/// slot shows (a slot keeps the buffer it views) and their bytes. The last
/// two are what [`let_go_idle`] leaves however long nothing asked for them.
pub(super) fn windows_held(windows: impl Iterator<Item = (usize, u64, usize, u32)>) -> [u64; 6] {
    let mut seen = std::collections::HashSet::new();
    let mut out = [0u64; 6];
    for (copy, bytes, holders, references) in windows {
        if !seen.insert(copy) {
            continue;
        }
        out[0] += 1;
        out[1] += bytes;
        if holders > 1 {
            out[2] += 1;
            out[3] += bytes;
        }
        if references > 1 {
            out[4] += 1;
            out[5] += bytes;
        }
    }
    out
}

/// Every build's memory line, once a minute and at the first report: the
/// process's memory beside what of the layer's grows with the time played
/// and what keeps it (a run whose memory grows for hours says here which of
/// these grew with it).
pub(crate) fn memory_line() {
    const EVERY_MS: u64 = 60_000;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let next = NEXT.load(Ordering::Relaxed);
    if now < next || NEXT.compare_exchange(next, now + EVERY_MS, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let windows = {
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        windows_held(loose.values().map(|s| {
            (Arc::as_ptr(s) as usize, s.len, Arc::strong_count(s), crate::host::references(&s.buffer))
        }))
    };
    let kept: u64 = POOL.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|v| v.capacity() as u64).sum();
    let numbered = crate::memory::held();
    let (started, finished) = crate::host::submissions();
    let waiting = crate::host::retired_waiting();
    tracing::info!(
        "memory: process {} MB private and resident; host copies of title memory {} alive {} MB; placed textures kept \
         {}; snapshot buffers kept {} MB; submissions started and not finished {}; objects waiting for one to finish {}",
        crate::host::private_resident() >> 20,
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed) >> 20,
        crate::resource::placed_textures(),
        kept >> 20,
        started.saturating_sub(finished),
        waiting,
    );
    tracing::info!(
        "  windows of title memory outside buffers {} alive {} MB ({} MB mapped in the card's memory), {} of them {} MB \
         held beside their table, {} of them {} MB shown by a view slot, {} let go so far {} MB",
        windows[0],
        windows[1] >> 20,
        MAPPED[0].load(Ordering::Relaxed) >> 20,
        windows[2],
        windows[3] >> 20,
        windows[4],
        windows[5] >> 20,
        LET_GO[0].load(Ordering::Relaxed),
        LET_GO[1].load(Ordering::Relaxed) >> 20,
    );
    tracing::info!(
        "  copies numbered for shaders that read title memory by address {} alive {} MB, {} of them {} MB named by \
         none lately, {} held by nothing else let go so far {} MB",
        numbered[0],
        numbered[1] >> 20,
        numbered[2],
        numbered[3] >> 20,
        numbered[4],
        numbered[5] >> 20,
    );
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

#[cfg(test)]
mod sweep_tests {
    use super::*;

    #[test]
    fn sweep_class_sorts_windows_by_their_holders() {
        assert_eq!(sweep_class(1, 1, 1, false, true), Sweep::LetGo);
        assert_eq!(sweep_class(2, 2, 1, false, true), Sweep::LetGo);
        assert_eq!(sweep_class(2, 1, 1, false, true), Sweep::Numbered);
        assert_eq!(sweep_class(2, 1, 3, false, true), Sweep::Numbered);
        assert_eq!(sweep_class(3, 1, 1, false, true), Sweep::Keep);
        assert_eq!(sweep_class(1, 1, 2, false, true), Sweep::Keep);
        assert_eq!(sweep_class(1, 1, 1, true, true), Sweep::Keep);
        assert_eq!(sweep_class(2, 1, 1, true, true), Sweep::Keep);
        assert_eq!(sweep_class(1, 1, 1, false, false), Sweep::Keep);
        assert_eq!(sweep_class(2, 1, 1, false, false), Sweep::Keep);
    }

    #[test]
    fn final_ok_allows_only_the_slots_of_runs_that_showed_it() {
        assert!(final_ok(2, 1, 2, 1, true));
        assert!(final_ok(2, 1, 1, 0, true));
        assert!(final_ok(3, 2, 1, 0, true));
        assert!(!final_ok(2, 1, 3, 1, true), "a regular slot beside the run's keeps the buffer");
        assert!(!final_ok(2, 1, 2, 0, true));
        assert!(!final_ok(3, 1, 1, 0, true), "a holder beside the keys and the taken copy");
        assert!(!final_ok(1, 1, 1, 0, true), "the taken copy is not alive: asked outside the numbering's lock");
        assert!(!final_ok(2, 1, 1, 0, false));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_numbered_window_goes_once_only_its_keys_hold_it() {
        const LEN: u64 = 4 << 20;
        let keys = [(0x1000_0000, LEN), (0x2000_0000, LEN), (0x3000_0000, LEN)];
        let [a, b, c] = keys.map(|(start, len)| window_for_test(start, len));
        let ptr = |s: &Arc<Shadow>| Arc::as_ptr(s) as usize;
        let (pa, pb, pc) = (ptr(&a), ptr(&b), ptr(&c));
        let mut map = LooseMap::new();
        map.insert(keys[0], a);
        map.insert(keys[1], b.clone());
        map.insert(keys[2], c.clone());
        let c_extra = c.clone();
        let refs = |_: &Shadow| 1;
        let mut let_go = Vec::new();
        let candidates = sweep_candidates(&mut map, |_| true, refs, &mut let_go);
        assert_eq!(let_go.iter().map(ptr).collect::<Vec<_>>(), [pa]);
        assert_eq!(candidates, [(pb, vec![keys[1]])]);
        assert_eq!(map.len(), 2);
        // `b` stands for the copy `crate::memory` took back, alive across `sweep_finish`.
        let taken = b;
        let b_extra = taken.clone();
        assert!(sweep_finish(&mut map, &candidates, &[(pb, 0)], |_| true, refs).is_empty(), "a live clone beside the table keeps it");
        drop(b_extra);
        assert!(sweep_finish(&mut map, &candidates, &[(pb, 0)], |_| false, refs).is_empty(), "asked for since: kept");
        assert!(
            sweep_finish(&mut map, &candidates, &[(pb, 0)], |_| true, |_| 2).is_empty(),
            "a slot of no run that showed it keeps the buffer"
        );
        let finished = sweep_finish(&mut map, &candidates, &[(pb, 1)], |_| true, |_| 2);
        assert_eq!(finished.iter().map(ptr).collect::<Vec<_>>(), [pb]);
        assert_eq!(map.keys().copied().collect::<Vec<_>>(), [keys[2]]);
        assert_eq!(Arc::strong_count(&taken), 2);
        drop(taken);
        assert_eq!(Arc::strong_count(&finished[0]), 1, "only the let-go list holds it once the taken copy goes");
        assert_eq!(ptr(&map[&keys[2]]), pc);
        assert_eq!(Arc::strong_count(&c_extra), 3);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_numbered_window_without_its_taken_copy_stays() {
        const LEN: u64 = 4 << 20;
        let key = (0x5000_0000, LEN);
        let s = window_for_test(key.0, key.1);
        let p = Arc::as_ptr(&s) as usize;
        let mut map = LooseMap::new();
        map.insert(key, s);
        let candidates = [(p, vec![key])];
        assert!(sweep_finish(&mut map, &candidates, &[(p, 0)], |_| true, |_| 1).is_empty());
        assert_eq!(map.len(), 1);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_window_under_two_keys_goes_once_with_both() {
        const LEN: u64 = 4 << 20;
        let s = window_for_test(0x4000_0000, LEN);
        let mut map = LooseMap::new();
        map.insert((0x4000_0000, LEN), s.clone());
        map.insert((0x4000_0000, LEN / 2), s.clone());
        let mut let_go = Vec::new();
        let extra = s.clone();
        assert!(sweep_candidates(&mut map, |_| true, |_| 1, &mut let_go).is_empty());
        assert!(let_go.is_empty(), "two holders beside the keys keep it");
        drop(extra);
        let candidates = sweep_candidates(&mut map, |_| true, |_| 1, &mut let_go);
        assert_eq!(candidates, [(Arc::as_ptr(&s) as usize, vec![(0x4000_0000, LEN / 2), (0x4000_0000, LEN)])]);
        drop(s);
        let candidates = sweep_candidates(&mut map, |_| true, |_| 1, &mut let_go);
        assert!(candidates.is_empty());
        assert_eq!(let_go.len(), 1);
        assert!(map.is_empty());
    }
}

use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release, SeqCst}, fence};

thread_local! {
    /// The heap (by address) and word this thread last took a single slot from.
    static HINT: Cell<(usize, u32)> = const { Cell::new((0, 0)) };
}

/// On a cache line of its own, so its writes do not evict what every taker reads.
#[repr(align(64))]
struct Own<T>(T);

/// A heap's dynamic slots, one bit per absolute slot (set: taken); bits outside the region and fixed slots stay set.
#[repr(align(64))]
pub(in super::super) struct DynSlots {
    taken: Box<[AtomicU64]>,
    word_base: u32,
    first: u32,
    end: u32,
    too_long: AtomicU32,
    runs: Mutex<()>,
    cursor: Own<AtomicU32>,
}

impl DynSlots {
    /// Slots `[base, base + len)`, of which the first `fixed` are never handed out or given back.
    pub(in super::super) fn new(base: u32, len: u32, fixed: u32) -> Self {
        let (first, end) = (base + fixed.min(len), base + len);
        let word_base = base / 64;
        let words = if len == 0 { 0 } else { end.div_ceil(64) - word_base };
        let taken = (0..words)
            .map(|w| {
                let at = (word_base + w) * 64;
                let held = (0..64u32).filter(|b| !(first..end).contains(&(at + b))).fold(0, |v, b| v | 1u64 << b);
                AtomicU64::new(held)
            })
            .collect();
        DynSlots {
            taken,
            word_base,
            first,
            end,
            too_long: AtomicU32::new(u32::MAX),
            runs: Mutex::new(()),
            cursor: Own(AtomicU32::new(0)),
        }
    }

    /// First of `n` contiguous slots, now taken; `None` is approximate, a lock-free scan can miss a slot freed behind it.
    pub(in super::super) fn take(&self, n: u32) -> Option<u32> {
        if n == 0 || n > self.end - self.first || n >= self.too_long.load(Relaxed) {
            return None;
        }
        let pass = || if n == 1 { self.take_one() } else { self.take_run(n) };
        if let Some(slot) = pass() {
            return Some(slot);
        }
        self.too_long.fetch_min(n, SeqCst);
        fence(SeqCst);
        let slot = pass()?;
        self.too_long.store(u32::MAX, Relaxed);
        Some(slot)
    }

    /// Frees the taken, non-fixed slots of `[first, first + n)`, calling `clear` on each while it is still taken; returns how many it freed.
    pub(in super::super) fn give(&self, first: u32, n: u32, mut clear: impl FnMut(u32)) -> u32 {
        let (from, to) = (first.max(self.first), first.saturating_add(n).min(self.end));
        if from >= to {
            return 0;
        }
        let base = self.word_base * 64;
        let mut freed = 0;
        for (w, mask) in spans(from - base, to - base) {
            let held = self.taken[w].load(Relaxed) & mask;
            if held == 0 {
                continue;
            }
            let mut rest = held;
            while rest != 0 {
                clear(base + w as u32 * 64 + rest.trailing_zeros());
                rest &= rest - 1;
            }
            freed += (self.taken[w].fetch_and(!held, Release) & held).count_ones();
        }
        if freed > 0 {
            self.after_free();
        }
        freed
    }

    /// Free slots now, by popcount (cold path).
    pub(in super::super) fn free_count(&self) -> u32 {
        self.taken.iter().map(|w| w.load(Relaxed).count_zeros()).sum()
    }

    /// The shortest run a scan found no room for since the last give (`u32::MAX`: none).
    pub(in super::super) fn too_long(&self) -> u32 {
        self.too_long.load(Relaxed)
    }

    fn take_one(&self) -> Option<u32> {
        let me = std::ptr::from_ref(self) as usize;
        let (heap, word) = HINT.get();
        if heap == me
            && let Some(slot) = self.claim_in(word as usize)
        {
            return Some(slot);
        }
        let words = self.taken.len();
        let from = self.cursor.0.fetch_add(1, Relaxed) as usize;
        (0..words).map(|k| (from + k) % words).find_map(|w| {
            let slot = self.claim_in(w)?;
            HINT.set((me, w as u32));
            Some(slot)
        })
    }

    fn claim_in(&self, w: usize) -> Option<u32> {
        let word = self.taken.get(w)?;
        let mut seen = word.load(Relaxed);
        while seen != u64::MAX {
            let bit = (!seen).trailing_zeros();
            match word.compare_exchange_weak(seen, seen | 1 << bit, Acquire, Relaxed) {
                Ok(_) => return Some((self.word_base + w as u32) * 64 + bit),
                Err(now) => seen = now,
            }
        }
        None
    }

    fn take_run(&self, n: u32) -> Option<u32> {
        let _runs = self.runs.lock().unwrap_or_else(|e| e.into_inner());
        let mut from = 0;
        while let Some(start) = self.find_run(from, n) {
            match self.claim_run(start, n) {
                Ok(()) => return Some(self.word_base * 64 + start),
                Err(past) => from = past,
            }
        }
        None
    }

    fn find_run(&self, from: u32, n: u32) -> Option<u32> {
        let total = self.taken.len() as u32 * 64;
        let (mut start, mut run, mut at) = (from, 0, from);
        while at < total && run < n {
            let word = self.taken[(at / 64) as usize].load(Relaxed);
            let step = if at % 64 == 0 && (word == 0 || word == u64::MAX) { 64 } else { 1 };
            if (word >> (at % 64)) & 1 == 0 {
                run += step;
            } else {
                run = 0;
                start = at + step;
            }
            at += step;
        }
        (run >= n).then_some(start)
    }

    /// Claims bits `[start, start + n)` or, on a clash, rolls back only what it set and returns the bit past the clash.
    fn claim_run(&self, start: u32, n: u32) -> Result<(), u32> {
        for (w, mask) in spans(start, start + n) {
            let prev = self.taken[w].fetch_or(mask, Acquire);
            let clash = prev & mask;
            if clash != 0 {
                for (v, set) in spans(start, w as u32 * 64) {
                    self.taken[v].fetch_and(!set, Relaxed);
                }
                self.taken[w].fetch_and(!(mask & !prev), Relaxed);
                self.after_free();
                return Err(w as u32 * 64 + 64 - clash.leading_zeros());
            }
        }
        Ok(())
    }

    fn after_free(&self) {
        fence(SeqCst);
        if self.too_long.load(Relaxed) != u32::MAX {
            self.too_long.store(u32::MAX, Relaxed);
        }
    }
}

/// Word index and mask of each word's share of bits `[from, to)`.
fn spans(from: u32, to: u32) -> impl Iterator<Item = (usize, u64)> {
    let mut at = from;
    std::iter::from_fn(move || {
        (at < to).then(|| {
            let upto = to.min((at / 64 + 1) * 64);
            let ones = if upto - at == 64 { u64::MAX } else { ((1u64 << (upto - at)) - 1) << (at % 64) };
            let w = (at / 64) as usize;
            at = upto;
            (w, ones)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicU8};

    const BASE: u32 = 1023;

    fn is_taken(d: &DynSlots, slot: u32) -> bool {
        let w = (slot / 64 - d.word_base) as usize;
        d.taken[w].load(Relaxed) & (1 << (slot % 64)) != 0
    }

    fn word_full(d: &DynSlots, word: u32) -> bool {
        d.taken[(word - d.word_base) as usize].load(Relaxed) == u64::MAX
    }

    #[test]
    fn fixed_prefix_and_staged_bits_are_never_handed_out() {
        let d = DynSlots::new(BASE, 200, 2);
        let mut singles: Vec<u32> = std::iter::from_fn(|| d.take(1)).collect();
        singles.sort_unstable();
        assert_eq!(singles, (BASE + 2..BASE + 200).collect::<Vec<_>>());
        assert_eq!(d.free_count(), 0);
        assert_eq!(d.give(BASE, 300, |_| {}), 198);
        assert!(is_taken(&d, BASE) && is_taken(&d, BASE + 1) && is_taken(&d, BASE - 1) && is_taken(&d, BASE + 200));
        while let Some(first) = d.take(7) {
            assert!(first >= BASE + 2 && first + 7 <= BASE + 200, "run {first} leaves the region");
        }
        assert!(d.free_count() < 7);
    }

    #[test]
    fn exhaustion_fails_fast_until_a_give() {
        let d = DynSlots::new(BASE, 70, 1);
        let held: Vec<u32> = std::iter::from_fn(|| d.take(1)).collect();
        assert_eq!(held.len(), 69);
        assert_eq!(d.too_long(), 1);
        let behind = held[10];
        d.taken[(behind / 64 - d.word_base) as usize].fetch_and(!(1 << (behind % 64)), Release);
        assert_eq!(d.take(1), None, "a failed scan is remembered until a give");
        assert_eq!(d.take(4), None);
        assert_eq!(d.give(held[40], 1, |_| {}), 1);
        assert_eq!(d.too_long(), u32::MAX);
        let mut again = [d.take(1).unwrap(), d.take(1).unwrap()];
        again.sort_unstable();
        assert_eq!(again, [behind, held[40]]);
    }

    #[test]
    fn run_is_contiguous_and_disjoint_from_singles() {
        let d = DynSlots::new(BASE, 4096, 2);
        let singles: Vec<u32> = (0..300).map(|_| d.take(1).unwrap()).collect();
        for &s in singles.iter().step_by(2) {
            assert_eq!(d.give(s, 1, |_| {}), 1);
        }
        let kept: Vec<u32> = singles.iter().skip(1).step_by(2).copied().collect();
        let first = d.take(1024).unwrap();
        let run = first..first + 1024;
        assert!(first >= BASE + 2 && run.end <= BASE + 4096);
        assert!(kept.iter().all(|s| !run.contains(s)));
        assert!(run.clone().all(|s| is_taken(&d, s)));
        assert_eq!(d.free_count(), 4094 - 150 - 1024);
        assert_eq!(d.give(first, 1024, |_| {}), 1024);
    }

    #[test]
    fn give_counts_only_taken_slots_and_twice_is_a_no_op() {
        let d = DynSlots::new(BASE, 300, 1);
        let first = d.take(10).unwrap();
        assert_eq!(d.give(first + 2, 1, |_| {}), 1);
        let mut cleared = Vec::new();
        assert_eq!(d.give(first, 10, |s| cleared.push(s)), 9);
        assert_eq!(cleared.len(), 9);
        assert!(!cleared.contains(&(first + 2)));
        assert_eq!(d.give(first, 10, |s| panic!("cleared free slot {s}")), 0);
        assert_eq!(d.give(BASE, 1, |s| panic!("cleared fixed slot {s}")), 0);
        assert!(is_taken(&d, BASE));
        assert_eq!(d.free_count(), 299);
    }

    #[test]
    fn clear_runs_while_the_slot_is_still_taken() {
        let d = DynSlots::new(BASE, 300, 1);
        let first = d.take(70).unwrap();
        let freed = d.give(first, 70, |s| assert!(is_taken(&d, s), "slot {s} freed before its clear"));
        assert_eq!(freed, 70);
        assert!((first..first + 70).all(|s| !is_taken(&d, s)));
    }

    #[test]
    fn empty_region_takes_and_gives_nothing() {
        let d = DynSlots::new(100, 0, 1);
        assert_eq!(d.take(1), None);
        assert_eq!(d.take(64), None);
        assert_eq!(d.give(100, 4, |s| panic!("cleared {s}")), 0);
        assert_eq!(d.free_count(), 0);
    }

    #[test]
    fn one_thread_fills_its_word_before_moving_on() {
        let d = DynSlots::new(BASE, 64 * 8, 1);
        std::thread::scope(|s| {
            s.spawn(|| {
                let (mut last, mut moves) = (None::<u32>, 0);
                while let Some(slot) = d.take(1) {
                    if let Some(prev) = last
                        && prev / 64 != slot / 64
                    {
                        assert!(word_full(&d, prev / 64), "left word {} before it was full", prev / 64);
                        moves += 1;
                    }
                    last = Some(slot);
                }
                assert_eq!(moves, 7);
            });
        });
    }

    #[test]
    fn concurrent_takes_and_gives_never_share_a_slot() {
        const THREADS: usize = 8;
        const OPS: usize = 200_000;
        let d = DynSlots::new(BASE, 4096, 2);
        let owner: Vec<AtomicU8> = (0..BASE + 4096 + 64).map(|_| AtomicU8::new(0)).collect();
        let hand = |s: u32| assert_eq!(owner[s as usize].swap(1, Relaxed), 0, "slot {s} handed out twice");
        let back = |s: u32| assert_eq!(owner[s as usize].swap(0, Relaxed), 1, "slot {s} given while free");
        let singles_done = AtomicBool::new(false);
        let runs = std::thread::scope(|scope| {
            let (d, hand, back, singles_done) = (&d, &hand, &back, &singles_done);
            let run_thread = scope.spawn(move || {
                let mut runs = 0;
                while !singles_done.load(Relaxed) {
                    let Some(first) = d.take(1024) else {
                        std::thread::yield_now();
                        continue;
                    };
                    (first..first + 1024).for_each(hand);
                    (first..first + 1024).for_each(back);
                    assert_eq!(d.give(first, 1024, |_| {}), 1024);
                    runs += 1;
                }
                runs
            });
            let singles: Vec<_> = (0..THREADS)
                .map(|t| {
                    scope.spawn(move || {
                        let mut held = VecDeque::new();
                        for i in 0..OPS {
                            let want = 1 + (i / 997 + t * 37) % 300;
                            if held.len() < want
                                && let Some(s) = d.take(1)
                            {
                                hand(s);
                                held.push_back(s);
                            } else if let Some(s) = held.pop_front() {
                                back(s);
                                assert_eq!(d.give(s, 1, |_| {}), 1);
                            }
                        }
                        for s in held {
                            back(s);
                            assert_eq!(d.give(s, 1, |_| {}), 1);
                        }
                    })
                })
                .collect();
            let singles_ok = singles.into_iter().all(|h| h.join().is_ok());
            singles_done.store(true, Relaxed);
            assert!(singles_ok, "a single-slot thread failed");
            run_thread.join().unwrap()
        });
        assert!(runs > 0, "the run thread never got a run");
        assert_eq!(d.free_count(), 4094);
        assert!(owner.iter().all(|o| o.load(Relaxed) == 0));
        let preset = (BASE / 64 * 64..BASE + 2).count() + ((BASE + 4096)..(BASE + 4096).div_ceil(64) * 64).count();
        let set: u32 = d.taken.iter().map(|w| w.load(Relaxed).count_ones()).sum();
        assert_eq!(set as usize, preset);
    }

    #[test]
    fn racing_exhaustion_against_give_never_loses_the_reset() {
        const ROUNDS: usize = 3_000;
        let d = DynSlots::new(BASE, 1024, 1);
        let start = std::sync::Barrier::new(3);
        let end = std::sync::Barrier::new(3);
        let gives = Mutex::new(Vec::new());
        let stuck = std::thread::scope(|s| {
            s.spawn(|| {
                for _ in 0..ROUNDS {
                    start.wait();
                    while d.take(1).is_some() {}
                    end.wait();
                }
            });
            s.spawn(|| {
                for _ in 0..ROUNDS {
                    start.wait();
                    for slot in gives.lock().unwrap().drain(..) {
                        d.give(slot, 1, |_| {});
                    }
                    end.wait();
                }
            });
            let mut stuck = Vec::new();
            for round in 0..ROUNDS as u32 {
                d.give(BASE, 1024, |_| {});
                while d.take(1).is_some() {}
                for k in 0..3 {
                    d.give(BASE + 1 + (round * 131 + k * 337) % 1023, 1, |_| {});
                }
                *gives.lock().unwrap() = (0..4).map(|k| BASE + 1 + (round * 61 + k * 251 + 7) % 1023).collect();
                start.wait();
                end.wait();
                if d.free_count() > 0 && d.take(1).is_none() {
                    stuck.push(round);
                }
            }
            stuck
        });
        assert!(stuck.is_empty(), "free slots behind a stuck fail-fast in rounds {stuck:?}");
    }
}

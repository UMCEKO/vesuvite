use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use larp_gpu_abi::FenceHandle;

use super::SET0_BINDING_COUNT;
use super::dirty::DirtyBits;

pub(super) type DirtyRun = (u32, u32, u32);

struct FrameEntry {
    open_lists: AtomicU32,
    // Leaf lock: never acquire another lock while holding it.
    pending: Mutex<Vec<(FenceHandle, u64)>>,
    dirty: DirtyBits,
}

impl FrameEntry {
    fn pending(&self) -> std::sync::MutexGuard<'_, Vec<(FenceHandle, u64)>> {
        self.pending.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn pending_mut(&mut self) -> &mut Vec<(FenceHandle, u64)> {
        self.pending.get_mut().unwrap_or_else(|e| e.into_inner())
    }
}

pub(super) struct FrameRing {
    current: usize,
    entries: Vec<FrameEntry>,
    scratch_runs: Vec<DirtyRun>,
    scratch_ranges: Vec<Range<usize>>,
    replayed: u64,
    replayed_bytes: u64,
    replay_bursts: u64,
    flip_waits: AtomicU64,
    flip_skips: AtomicU64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum FlipPrep {
    Skip {
        next: usize,
        open: u32,
    },
    Wait {
        prev: usize,
        next: usize,
        fence: FenceHandle,
        val: u64,
        dropped: u32,
    },
    Ready {
        prev: usize,
        next: usize,
        dropped: u32,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum FlipCommit {
    Stale,
    Retry,
    Flipped {
        from: usize,
        to: usize,
        replayed: u64,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum SyncPrep {
    NoOp,
    Wait {
        fence: FenceHandle,
        val: u64,
        dropped: u32,
    },
    Ready {
        dropped: u32,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct SyncCommit {
    pub from: usize,
    pub to: usize,
    pub replayed: u64,
    pub bytes: u64,
    pub bursts: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum SyncOutcome {
    Clean,
    Retry,
    Replayed(SyncCommit),
}

impl FrameRing {
    pub(super) fn new(frame_set_count: usize, counts: [u32; SET0_BINDING_COUNT]) -> Self {
        assert!(
            frame_set_count > 0,
            "FrameRing needs at least one frame set"
        );
        Self {
            current: 0,
            entries: (0..frame_set_count)
                .map(|_| FrameEntry {
                    open_lists: AtomicU32::new(0),
                    pending: Mutex::new(Vec::new()),
                    dirty: DirtyBits::new(counts),
                })
                .collect(),
            scratch_runs: Vec::new(),
            scratch_ranges: Vec::new(),
            replayed: 0,
            replayed_bytes: 0,
            replay_bursts: 0,
            flip_waits: AtomicU64::new(0),
            flip_skips: AtomicU64::new(0),
        }
    }

    pub(super) fn current(&self) -> usize {
        self.current
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn mark_others(&self, cur: usize, binding: u32, start: u32, count: u32) {
        for (i, entry) in self.entries.iter().enumerate() {
            if i != cur {
                entry.dirty.mark(binding, start, count);
            }
        }
    }

    pub(super) fn pin(&self) -> usize {
        self.entries[self.current]
            .open_lists
            .fetch_add(1, Ordering::AcqRel);
        self.current
    }

    pub(super) fn release(&self, idx: usize, submitted: Option<(FenceHandle, u64)>) {
        let Some(entry) = self.entries.get(idx) else {
            return;
        };
        if let Some((fence, val)) = submitted {
            let mut pending = entry.pending();
            if let Some(existing) = pending.iter_mut().find(|(f, _)| *f == fence) {
                existing.1 = existing.1.max(val);
            } else {
                pending.push((fence, val));
            }
        }
        let _ = entry
            .open_lists
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1));
    }

    pub(super) fn poll_ready(
        &self,
        idx: usize,
        poll: impl Fn(FenceHandle) -> Option<u64>,
    ) -> (Option<(FenceHandle, u64)>, u32) {
        let mut unready = None;
        let mut dropped = 0u32;
        self.entries[idx]
            .pending()
            .retain(|&(fence, val)| match poll(fence) {
                None => {
                    dropped += 1;
                    false
                }
                Some(cur) if cur >= val => false,
                Some(_) => {
                    unready.get_or_insert((fence, val));
                    true
                }
            });
        (unready, dropped)
    }

    pub(super) fn prepare_flip(
        &self,
        count_wait: bool,
        poll: impl Fn(FenceHandle) -> Option<u64>,
    ) -> FlipPrep {
        let prev = self.current;
        let next = (prev + 1) % self.entries.len();
        let open = self.entries[next].open_lists.load(Ordering::Acquire);
        if open > 0 {
            self.flip_skips.fetch_add(1, Ordering::Relaxed);
            return FlipPrep::Skip { next, open };
        }
        let (unready, dropped) = self.poll_ready(next, poll);
        match unready {
            Some((fence, val)) => {
                if count_wait {
                    self.flip_waits.fetch_add(1, Ordering::Relaxed);
                }
                FlipPrep::Wait {
                    prev,
                    next,
                    fence,
                    val,
                    dropped,
                }
            }
            None => FlipPrep::Ready {
                prev,
                next,
                dropped,
            },
        }
    }

    pub(super) fn commit_flip<F>(&mut self, expect_prev: usize, mut replay: F) -> FlipCommit
    where
        F: FnMut(usize, usize, &[DirtyRun], &mut Vec<Range<usize>>) -> (u64, u64),
    {
        if self.current != expect_prev {
            return FlipCommit::Stale;
        }
        let next = (self.current + 1) % self.entries.len();
        let entry = &mut self.entries[next];
        if *entry.open_lists.get_mut() > 0 || !entry.pending_mut().is_empty() {
            return FlipCommit::Retry;
        }
        let replayed = entry.dirty.drain_runs(&mut self.scratch_runs);
        if replayed > 0 {
            let (bytes, bursts) = replay(
                self.current,
                next,
                &self.scratch_runs,
                &mut self.scratch_ranges,
            );
            self.replayed += replayed;
            self.replayed_bytes += bytes;
            self.replay_bursts += bursts;
        }
        let from = self.current;
        self.current = next;
        FlipCommit::Flipped {
            from,
            to: next,
            replayed,
        }
    }

    pub(super) fn needs_sync(&self, target: usize) -> bool {
        target < self.entries.len()
            && target != self.current
            && !self.entries[target].dirty.is_empty()
    }

    pub(super) fn prepare_sync(
        &self,
        target: usize,
        poll: impl Fn(FenceHandle) -> Option<u64>,
    ) -> SyncPrep {
        if !self.needs_sync(target) {
            return SyncPrep::NoOp;
        }
        match self.poll_ready(target, poll) {
            (Some((fence, val)), dropped) => SyncPrep::Wait {
                fence,
                val,
                dropped,
            },
            (None, dropped) => SyncPrep::Ready { dropped },
        }
    }

    // A fence released after prepare_sync may still be using `target`, so it forces a re-poll.
    pub(super) fn commit_sync<F>(&mut self, target: usize, mut replay: F) -> SyncOutcome
    where
        F: FnMut(usize, usize, &[DirtyRun], &mut Vec<Range<usize>>) -> (u64, u64),
    {
        if target >= self.entries.len() || target == self.current {
            return SyncOutcome::Clean;
        }
        let entry = &mut self.entries[target];
        if entry.dirty.is_empty() {
            return SyncOutcome::Clean;
        }
        if !entry.pending_mut().is_empty() {
            return SyncOutcome::Retry;
        }
        let replayed = entry.dirty.drain_runs(&mut self.scratch_runs);
        if replayed == 0 {
            return SyncOutcome::Clean;
        }
        let (bytes, bursts) = replay(
            self.current,
            target,
            &self.scratch_runs,
            &mut self.scratch_ranges,
        );
        self.replayed += replayed;
        self.replayed_bytes += bytes;
        self.replay_bursts += bursts;
        SyncOutcome::Replayed(SyncCommit {
            from: self.current,
            to: target,
            replayed,
            bytes,
            bursts,
        })
    }

    pub(super) fn note_flip_skip(&self) -> u64 {
        self.flip_skips.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub(super) fn replayed(&self) -> u64 {
        self.replayed
    }

    pub(super) fn replayed_bytes(&self) -> u64 {
        self.replayed_bytes
    }

    pub(super) fn replay_bursts(&self) -> u64 {
        self.replay_bursts
    }

    pub(super) fn flip_waits(&self) -> u64 {
        self.flip_waits.load(Ordering::Relaxed)
    }

    pub(super) fn flip_skips(&self) -> u64 {
        self.flip_skips.load(Ordering::Relaxed)
    }

    pub(super) fn open_lists(&self, idx: usize) -> u32 {
        self.entries
            .get(idx)
            .map_or(0, |e| e.open_lists.load(Ordering::Acquire))
    }

    pub(super) fn pending_len(&self, idx: usize) -> usize {
        self.entries.get(idx).map_or(0, |e| e.pending().len())
    }
}

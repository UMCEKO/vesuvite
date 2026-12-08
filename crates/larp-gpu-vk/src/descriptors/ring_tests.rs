use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use larp_gpu_abi::FenceHandle;

use super::SET0_BINDING_COUNT;
use super::ring::{DirtyRun, FlipCommit, FlipPrep, FrameRing, SyncCommit, SyncOutcome, SyncPrep};

fn fence(i: u32) -> FenceHandle {
    FenceHandle::from_parts(i, 1)
}

fn counts(n: u32) -> [u32; SET0_BINDING_COUNT] {
    [n; SET0_BINDING_COUNT]
}

fn no_replay(_: usize, _: usize, _: &[DirtyRun], _: &mut Vec<Range<usize>>) -> (u64, u64) {
    panic!("replay must not run")
}

fn flip_now(ring: &mut FrameRing) -> FlipCommit {
    let prev = ring.current();
    ring.commit_flip(prev, |_, _, _, _| (0, 0))
}

#[test]
fn pin_release_refcounts_and_saturates_at_zero() {
    let ring = FrameRing::new(3, counts(64));
    assert_eq!(ring.pin(), 0);
    assert_eq!(ring.pin(), 0);
    assert_eq!(ring.open_lists(0), 2);
    ring.release(0, None);
    assert_eq!(ring.open_lists(0), 1);
    ring.release(0, None);
    assert_eq!(ring.open_lists(0), 0);
    ring.release(0, None);
    assert_eq!(ring.open_lists(0), 0);
    ring.release(7, Some((fence(1), 5)));
    assert_eq!(ring.open_lists(7), 0);
    assert_eq!(ring.pending_len(0), 0);
}

#[test]
fn release_merges_duplicate_fences_to_max_value() {
    let ring = FrameRing::new(2, counts(64));
    let (f1, f2) = (fence(1), fence(2));
    for _ in 0..3 {
        ring.pin();
    }
    ring.release(0, Some((f1, 5)));
    ring.release(0, Some((f1, 3)));
    ring.release(0, Some((f2, 2)));
    assert_eq!(ring.pending_len(0), 2);
    assert_eq!(ring.open_lists(0), 0);
    let at4 = |f: FenceHandle| Some(if f == f1 { 4 } else { 2 });
    assert_eq!(ring.poll_ready(0, at4), (Some((f1, 5)), 0));
    assert_eq!(ring.pending_len(0), 1);
    assert_eq!(ring.poll_ready(0, |_| Some(5)), (None, 0));
    assert_eq!(ring.pending_len(0), 0);
}

#[test]
fn prepare_flip_skips_while_next_has_open_lists() {
    let mut ring = FrameRing::new(2, counts(64));
    assert_eq!(ring.pin(), 0);
    assert_eq!(
        flip_now(&mut ring),
        FlipCommit::Flipped {
            from: 0,
            to: 1,
            replayed: 0
        }
    );
    assert_eq!(
        ring.prepare_flip(true, |_| Some(0)),
        FlipPrep::Skip { next: 0, open: 1 }
    );
    assert_eq!(ring.flip_skips(), 1);
    assert_eq!(ring.current(), 1);
    assert_eq!(ring.commit_flip(1, no_replay), FlipCommit::Retry);
    assert_eq!(ring.current(), 1);
    ring.release(0, None);
    assert_eq!(
        ring.prepare_flip(true, |_| Some(0)),
        FlipPrep::Ready {
            prev: 1,
            next: 0,
            dropped: 0
        }
    );
    assert_eq!(
        flip_now(&mut ring),
        FlipCommit::Flipped {
            from: 1,
            to: 0,
            replayed: 0
        }
    );
    assert_eq!(ring.flip_skips(), 1);
    assert_eq!(ring.flip_waits(), 0);
}

#[test]
fn prepare_flip_waits_drops_invalid_and_advances_once_signalled() {
    let mut ring = FrameRing::new(2, counts(64));
    let (good, bad) = (fence(1), fence(99));
    ring.pin();
    ring.pin();
    assert!(matches!(
        flip_now(&mut ring),
        FlipCommit::Flipped { to: 1, .. }
    ));
    ring.release(0, Some((good, 10)));
    ring.release(0, Some((bad, 3)));
    let value = AtomicU64::new(5);
    let poll = |f: FenceHandle| (f == good).then(|| value.load(Ordering::Acquire));
    assert_eq!(
        ring.prepare_flip(true, poll),
        FlipPrep::Wait {
            prev: 1,
            next: 0,
            fence: good,
            val: 10,
            dropped: 1
        }
    );
    assert_eq!(ring.flip_waits(), 1);
    assert_eq!(ring.pending_len(0), 1);
    assert!(matches!(
        ring.prepare_flip(false, poll),
        FlipPrep::Wait { dropped: 0, .. }
    ));
    assert_eq!(ring.flip_waits(), 1);
    assert_eq!(ring.commit_flip(1, no_replay), FlipCommit::Retry);
    value.store(10, Ordering::Release);
    assert_eq!(
        ring.prepare_flip(true, poll),
        FlipPrep::Ready {
            prev: 1,
            next: 0,
            dropped: 0
        }
    );
    assert_eq!(
        flip_now(&mut ring),
        FlipCommit::Flipped {
            from: 1,
            to: 0,
            replayed: 0
        }
    );
    assert_eq!(ring.flip_waits(), 1);
    assert_eq!(ring.note_flip_skip(), 1);
}

#[test]
fn commit_flip_rejects_stale_expected_prev() {
    let mut ring = FrameRing::new(3, counts(64));
    assert_eq!(ring.commit_flip(2, no_replay), FlipCommit::Stale);
    assert_eq!(ring.current(), 0);
}

#[test]
fn commit_flip_replays_only_next_dirty_runs() {
    let mut ring = FrameRing::new(3, counts(256));
    ring.mark_others(0, 2, 10, 3);
    ring.mark_others(0, 2, 13, 1);
    ring.mark_others(0, 5, 200, 2);
    assert!(!ring.needs_sync(0));
    let mut seen = Vec::new();
    let commit = ring.commit_flip(0, |from, to, runs, ranges| {
        ranges.clear();
        ranges.push(0..48);
        seen.push((from, to, runs.to_vec()));
        (48, 2)
    });
    assert_eq!(
        commit,
        FlipCommit::Flipped {
            from: 0,
            to: 1,
            replayed: 6
        }
    );
    assert_eq!(seen, vec![(0, 1, vec![(2, 10, 4), (5, 200, 2)])]);
    assert_eq!(
        (ring.replayed(), ring.replayed_bytes(), ring.replay_bursts()),
        (6, 48, 2)
    );
    assert!(ring.needs_sync(2));
    assert!(!ring.needs_sync(1));
    assert!(!ring.needs_sync(0));
    assert!(!ring.needs_sync(9));
}

#[test]
fn commit_sync_early_outs_and_replays_only_target() {
    let mut ring = FrameRing::new(3, counts(64));
    assert_eq!(ring.commit_sync(0, no_replay), SyncOutcome::Clean);
    assert_eq!(ring.commit_sync(1, no_replay), SyncOutcome::Clean);
    assert_eq!(ring.commit_sync(5, no_replay), SyncOutcome::Clean);
    assert_eq!(ring.prepare_sync(1, |_| Some(0)), SyncPrep::NoOp);
    ring.mark_others(0, 1, 5, 2);
    assert_eq!(ring.commit_sync(0, no_replay), SyncOutcome::Clean);
    assert_eq!(
        ring.prepare_sync(1, |_| Some(0)),
        SyncPrep::Ready { dropped: 0 }
    );
    let mut seen = Vec::new();
    let out = ring.commit_sync(1, |from, to, runs, _| {
        seen.push((from, to, runs.to_vec()));
        (16, 1)
    });
    let expect = SyncCommit {
        from: 0,
        to: 1,
        replayed: 2,
        bytes: 16,
        bursts: 1,
    };
    assert_eq!(out, SyncOutcome::Replayed(expect));
    assert_eq!(seen, vec![(0, 1, vec![(1, 5, 2)])]);
    assert!(!ring.needs_sync(1));
    assert!(ring.needs_sync(2));
    assert_eq!(ring.current(), 0);
    assert_eq!(
        (ring.replayed(), ring.replayed_bytes(), ring.replay_bursts()),
        (2, 16, 1)
    );
    assert_eq!(ring.commit_sync(1, no_replay), SyncOutcome::Clean);
}

#[test]
fn commit_sync_waits_for_target_fences_and_retries_on_late_release() {
    let mut ring = FrameRing::new(3, counts(64));
    let (f1, f2) = (fence(1), fence(2));
    ring.pin();
    ring.pin();
    assert!(matches!(
        flip_now(&mut ring),
        FlipCommit::Flipped { to: 1, .. }
    ));
    ring.release(0, Some((f1, 4)));
    ring.mark_others(1, 0, 0, 1);
    let v1 = AtomicU64::new(1);
    let poll = |f: FenceHandle| {
        Some(if f == f1 {
            v1.load(Ordering::Acquire)
        } else {
            9
        })
    };
    assert_eq!(
        ring.prepare_sync(0, poll),
        SyncPrep::Wait {
            fence: f1,
            val: 4,
            dropped: 0
        }
    );
    assert_eq!(ring.commit_sync(0, no_replay), SyncOutcome::Retry);
    assert!(ring.needs_sync(0));
    v1.store(4, Ordering::Release);
    assert_eq!(ring.prepare_sync(0, poll), SyncPrep::Ready { dropped: 0 });
    ring.release(0, Some((f2, 9)));
    assert_eq!(ring.commit_sync(0, no_replay), SyncOutcome::Retry);
    assert_eq!(ring.prepare_sync(0, poll), SyncPrep::Ready { dropped: 0 });
    let out = ring.commit_sync(0, |_, _, runs, _| {
        (runs.len() as u64 * 8, runs.len() as u64)
    });
    assert!(matches!(
        out,
        SyncOutcome::Replayed(SyncCommit {
            from: 1,
            to: 0,
            replayed: 1,
            ..
        })
    ));
    assert_eq!(ring.prepare_sync(0, poll), SyncPrep::NoOp);
    assert!(ring.needs_sync(2));
    assert_eq!(ring.open_lists(0), 0);
}

const SLOTS: u32 = 384;
const BINDINGS: u32 = SET0_BINDING_COUNT as u32;
const TOTAL_SLOTS: usize = (SLOTS * BINDINGS) as usize;
const STRIPES: usize = 128;
const WRITERS: usize = 16;
const SUBMITTERS: usize = 4;
const FLIP_TARGET: u64 = 300;
const MIN_WRITES: u64 = 2000;
const MIN_SUBMITS: u64 = 100;
const WAIT_LIMIT: Duration = Duration::from_secs(30);
const STRESS_LIMIT: Duration = Duration::from_secs(120);

#[repr(align(64))]
struct Stripe(Mutex<()>);

struct SetOnDrop<'a>(&'a AtomicBool);

impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

struct World {
    ring: RwLock<FrameRing>,
    stripes: Box<[Stripe]>,
    shadow: Box<[AtomicU64]>,
    regions: Box<[Box<[AtomicU64]>]>,
    fence_values: Box<[AtomicU64]>,
    submitted: Box<[Box<[AtomicU64]>]>,
    stamp: AtomicU64,
    flips: AtomicU64,
    syncs: AtomicU64,
    sync_retries: AtomicU64,
    flip_retries: AtomicU64,
    flipper_done: AtomicBool,
    violations: Mutex<Vec<String>>,
}

fn atomics(n: usize) -> Box<[AtomicU64]> {
    (0..n).map(|_| AtomicU64::new(0)).collect()
}

impl World {
    fn new(sets: usize) -> Self {
        Self {
            ring: RwLock::new(FrameRing::new(sets, counts(SLOTS))),
            stripes: (0..STRIPES).map(|_| Stripe(Mutex::new(()))).collect(),
            shadow: atomics(TOTAL_SLOTS),
            regions: (0..sets).map(|_| atomics(TOTAL_SLOTS)).collect(),
            fence_values: atomics(SUBMITTERS),
            submitted: (0..sets).map(|_| atomics(SUBMITTERS)).collect(),
            stamp: AtomicU64::new(0),
            flips: AtomicU64::new(0),
            syncs: AtomicU64::new(0),
            sync_retries: AtomicU64::new(0),
            flip_retries: AtomicU64::new(0),
            flipper_done: AtomicBool::new(false),
            violations: Mutex::new(Vec::new()),
        }
    }

    fn poll(&self, f: FenceHandle) -> Option<u64> {
        self.fence_values
            .get(f.index() as usize)
            .map(|v| v.load(Ordering::Acquire))
    }

    fn wait(&self, f: FenceHandle, val: u64) {
        let deadline = Instant::now() + WAIT_LIMIT;
        while self.poll(f).is_some_and(|cur| cur < val) {
            assert!(
                Instant::now() < deadline,
                "fake fence {f:?} never reached {val}"
            );
            thread::yield_now();
        }
    }

    fn violation(&self, msg: String) {
        self.violations.lock().unwrap().push(msg);
    }

    fn write(&self, rng: &mut Rng) {
        let r = rng.next();
        let binding = (r % u64::from(BINDINGS)) as u32;
        let slot = ((r >> 8) % u64::from(SLOTS)) as u32;
        let i = (binding * SLOTS + slot) as usize;
        let ring = self.ring.read().unwrap();
        let cur = ring.current();
        let _stripe = self.stripes[slot as usize % STRIPES].0.lock().unwrap();
        let v = self.stamp.fetch_add(1, Ordering::Relaxed) + 1;
        self.shadow[i].store(v, Ordering::Relaxed);
        self.regions[cur][i].store(v, Ordering::Relaxed);
        ring.mark_others(cur, binding, slot, 1);
    }

    fn replay(
        &self,
        from: usize,
        to: usize,
        runs: &[DirtyRun],
        ranges: &mut Vec<Range<usize>>,
    ) -> (u64, u64) {
        if from == to {
            self.violation(format!("replay into the current region {to}"));
        }
        ranges.clear();
        for &(binding, start, len) in runs {
            let base = (binding * SLOTS + start) as usize;
            let end = base + len as usize;
            for i in base..end {
                self.regions[to][i]
                    .store(self.shadow[i].load(Ordering::Relaxed), Ordering::Relaxed);
            }
            match ranges.last_mut() {
                Some(last) if last.end == base * 8 => last.end = end * 8,
                _ => ranges.push(base * 8..end * 8),
            }
        }
        let bytes = ranges.iter().map(|r| (r.end - r.start) as u64).sum();
        (bytes, ranges.len() as u64)
    }

    fn check_fences_ready(&self, region: usize, what: &str) {
        for (f, sub) in self.submitted[region].iter().enumerate() {
            let want = sub.load(Ordering::Acquire);
            let have = self.fence_values[f].load(Ordering::Acquire);
            if have < want {
                self.violation(format!(
                    "{what} into {region}: fence {f} at {have} < {want}"
                ));
            }
        }
    }

    fn advance_frame(&self) -> bool {
        let mut counted = false;
        loop {
            let prep = self
                .ring
                .read()
                .unwrap()
                .prepare_flip(!counted, |f| self.poll(f));
            match prep {
                FlipPrep::Skip { .. } => return false,
                FlipPrep::Wait { fence, val, .. } => {
                    counted = true;
                    self.wait(fence, val);
                }
                FlipPrep::Ready { prev, .. } => {
                    let mut ring = self.ring.write().unwrap();
                    match ring.commit_flip(prev, |from, to, runs, ranges| {
                        self.replay(from, to, runs, ranges)
                    }) {
                        FlipCommit::Flipped { from, to, .. } => {
                            if ring.open_lists(to) != 0 || ring.pending_len(to) != 0 {
                                self.violation(format!("flip {from}->{to} with open lists"));
                            }
                            self.check_fences_ready(to, "flip");
                            self.flips.fetch_add(1, Ordering::Relaxed);
                            return true;
                        }
                        FlipCommit::Retry => {
                            self.flip_retries.fetch_add(1, Ordering::Relaxed);
                        }
                        FlipCommit::Stale => return false,
                    }
                }
            }
        }
    }

    fn sync_pinned(&self, idx: usize) {
        loop {
            let prep = self
                .ring
                .read()
                .unwrap()
                .prepare_sync(idx, |f| self.poll(f));
            match prep {
                SyncPrep::NoOp => return,
                SyncPrep::Wait { fence, val, .. } => self.wait(fence, val),
                SyncPrep::Ready { .. } => {
                    let mut ring = self.ring.write().unwrap();
                    match ring.commit_sync(idx, |from, to, runs, ranges| {
                        self.replay(from, to, runs, ranges)
                    }) {
                        SyncOutcome::Retry => {
                            self.sync_retries.fetch_add(1, Ordering::Relaxed);
                        }
                        SyncOutcome::Clean => return,
                        SyncOutcome::Replayed(commit) => {
                            self.check_fences_ready(commit.to, "sync");
                            self.syncs.fetch_add(1, Ordering::Relaxed);
                            return;
                        }
                    }
                }
            }
        }
    }

    fn submitter(&self, t: usize, tx: mpsc::Sender<(usize, u64)>) {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (t as u64 + 101));
        let own = fence(t as u32);
        let invalid = fence((SUBMITTERS + 7) as u32);
        let mut val = 0u64;
        let mut n = 0u64;
        while n < MIN_SUBMITS || !self.flipper_done.load(Ordering::Acquire) {
            n += 1;
            let idx = self.ring.read().unwrap().pin();
            for _ in 0..(rng.next() % 6) {
                self.write(&mut rng);
            }
            self.sync_pinned(idx);
            let submitted = match n % 10 {
                7 => None,
                9 => Some((invalid, 1)),
                _ => {
                    val += 1;
                    Some((own, val))
                }
            };
            {
                let ring = self.ring.read().unwrap();
                if let Some((f, v)) = submitted
                    && f == own
                {
                    self.submitted[idx][t].fetch_max(v, Ordering::AcqRel);
                }
                ring.release(idx, submitted);
            }
            if matches!(submitted, Some((f, _)) if f == own) {
                tx.send((t, val)).unwrap();
            }
        }
    }
}

fn run_stress(sets: usize) -> String {
    let world = World::new(sets);
    let (tx, rx) = mpsc::channel::<(usize, u64)>();
    let attempts = thread::scope(|s| {
        let w = &world;
        let signaler = s.spawn(move || {
            let mut batch = Vec::new();
            while let Ok(first) = rx.recv() {
                batch.push(first);
                batch.extend(rx.try_iter());
                thread::sleep(Duration::from_micros(20));
                for (t, val) in batch.drain(..) {
                    w.fence_values[t].fetch_max(val, Ordering::AcqRel);
                }
            }
        });
        let flipper = s.spawn(move || {
            let _done = SetOnDrop(&w.flipper_done);
            let deadline = Instant::now() + WAIT_LIMIT;
            let mut attempts = 0u64;
            while w.flips.load(Ordering::Relaxed) < FLIP_TARGET {
                w.advance_frame();
                attempts += 1;
                assert!(
                    Instant::now() < deadline,
                    "only {} flips landed in {attempts} attempts",
                    w.flips.load(Ordering::Relaxed)
                );
                thread::yield_now();
            }
            attempts
        });
        let writers: Vec<_> = (0..WRITERS)
            .map(|t| {
                s.spawn(move || {
                    let mut rng = Rng(0xd1b5_4a32_d192_ed03 ^ (t as u64 + 1));
                    let mut n = 0u64;
                    while n < MIN_WRITES || !w.flipper_done.load(Ordering::Acquire) {
                        w.write(&mut rng);
                        n += 1;
                        if n.is_multiple_of(64) {
                            thread::yield_now();
                        }
                    }
                })
            })
            .collect();
        let submitters: Vec<_> = (0..SUBMITTERS)
            .map(|t| {
                let tx = tx.clone();
                s.spawn(move || w.submitter(t, tx))
            })
            .collect();
        drop(tx);
        let attempts = flipper.join().unwrap();
        for h in writers.into_iter().chain(submitters) {
            h.join().unwrap();
        }
        signaler.join().unwrap();
        attempts
    });

    let flips_during = world.flips.load(Ordering::Relaxed);
    assert!(
        flips_during >= FLIP_TARGET,
        "only {flips_during} flips landed"
    );
    {
        let ring = world.ring.read().unwrap();
        for i in 0..sets {
            assert_eq!(ring.open_lists(i), 0, "region {i} still pinned");
        }
    }
    for k in 0..sets {
        assert!(world.advance_frame(), "quiesced flip {k} did not land");
    }
    let violations = world.violations.lock().unwrap();
    assert!(
        violations.is_empty(),
        "invariant violations: {:?}",
        &violations[..violations.len().min(8)]
    );
    let ring = world.ring.read().unwrap();
    for (r, region) in world.regions.iter().enumerate() {
        assert!(!ring.needs_sync(r), "region {r} still dirty");
        let lost = (0..TOTAL_SLOTS)
            .filter(|&i| {
                region[i].load(Ordering::Relaxed) != world.shadow[i].load(Ordering::Relaxed)
            })
            .count();
        assert_eq!(lost, 0, "region {r} lost {lost} updates");
    }
    format!(
        "sets={sets} writes={} attempts={attempts} flips={flips_during} flip_waits={} flip_skips={} flip_retries={} syncs={} sync_retries={} replayed={} bytes={} bursts={}",
        world.stamp.load(Ordering::Relaxed),
        ring.flip_waits(),
        ring.flip_skips(),
        world.flip_retries.load(Ordering::Relaxed),
        world.syncs.load(Ordering::Relaxed),
        world.sync_retries.load(Ordering::Relaxed),
        ring.replayed(),
        ring.replayed_bytes(),
        ring.replay_bursts(),
    )
}

fn stress_with_watchdog(sets: usize) {
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let summary = run_stress(sets);
        let _ = tx.send(summary);
    });
    match rx.recv_timeout(STRESS_LIMIT) {
        Ok(summary) => {
            eprintln!("{summary}");
            handle.join().unwrap();
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            std::panic::resume_unwind(handle.join().unwrap_err());
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("frame ring stress with {sets} sets deadlocked (> {STRESS_LIMIT:?})")
        }
    }
}

#[test]
fn stress_lat1_two_sets_loses_no_updates() {
    stress_with_watchdog(2);
}

#[test]
fn stress_lat2_three_sets_loses_no_updates() {
    stress_with_watchdog(3);
}

#[test]
fn ring_is_shareable_across_threads() {
    let ring = Arc::new(RwLock::new(FrameRing::new(2, counts(8))));
    let pins: Vec<_> = (0..8)
        .map(|_| {
            let ring = Arc::clone(&ring);
            thread::spawn(move || {
                let r = ring.read().unwrap();
                let idx = r.pin();
                r.release(idx, Some((fence(1), 1)));
            })
        })
        .collect();
    for h in pins {
        h.join().unwrap();
    }
    let r = ring.read().unwrap();
    assert_eq!(r.open_lists(0), 0);
    assert_eq!(r.pending_len(0), 1);
}

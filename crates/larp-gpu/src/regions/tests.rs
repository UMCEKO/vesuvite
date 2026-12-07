use super::*;

#[test]
fn range_set_inline_and_overflow_contains_and_meets() {
    let set: RangeSet<2> = RangeSet::new();
    assert!(!set.contains(0x1000, 0x100));
    assert!(!set.meets(0x1000, 0x100));

    assert!(set.add(0x1000, 0x1000));
    // Duplicate or sub-range must be ignored.
    assert!(!set.add(0x1200, 0x400));
    assert_eq!(set.count.load(Relaxed), 1);

    assert!(set.contains(0x1000, 0x1000));
    assert!(set.contains(0x1FFF, 0));
    assert!(!set.contains(0x2000, 0));
    assert!(!set.contains(0x1800, 0x1000));
    assert!(set.meets(0x1800, 0x1000));
    assert!(set.meets(0x0800, 0x0801));
    assert!(!set.meets(0x0800, 0x0800));

    // Fill second inline slot and spill a third into overflow.
    assert!(set.add(0x4000, 0x1000));
    assert!(set.add(0x8000, 0x2000));
    assert_eq!(set.count.load(Relaxed), 3);
    assert!(!set.add(0x8100, 0x100));

    assert!(set.contains(0x4000, 0x100));
    assert!(set.contains(0x8000, 0x2000));
    assert!(set.meets(0x9FFF, 0x100));
    assert!(!set.meets(0xA000, 0x100));

    // Near usize::MAX must saturate cleanly without overflow.
    assert!(set.add(usize::MAX - 0xFF, 0x100));
    assert!(set.contains(usize::MAX - 0xFF, 0xFF));
    assert!(!set.contains(usize::MAX - 0x100, 0x100));
}

#[test]
fn range_set_concurrent_publish_and_overflow_stress() {
    use std::sync::Barrier;
    use std::sync::atomic::AtomicBool;

    const ROUNDS: usize = 32;
    const WRITERS: usize = 2;
    const READERS: usize = 4;
    // Exceeds HEAP_INLINE (8) so every round crosses the inline-to-overflow boundary.
    const TOTAL: usize = HEAP_INLINE * 3;
    const STRIDE: usize = 0x10_0000;
    const LEN: usize = 0x1000;

    for _ in 0..ROUNDS {
        let set: RangeSet<HEAP_INLINE> = RangeSet::new();
        let published: [AtomicBool; TOTAL] = [const { AtomicBool::new(false) }; TOTAL];
        let done = AtomicBool::new(false);
        let writers_done = AtomicUsize::new(0);
        let start = Barrier::new(WRITERS + READERS);

        let (set_ref, published_ref, done_ref, writers_done_ref, start_ref) =
            (&set, &published, &done, &writers_done, &start);

        std::thread::scope(|s| {
            for r in 0..READERS {
                s.spawn(move || {
                    let mut seen = [false; TOTAL];
                    start_ref.wait();
                    let mut iter = 0usize;
                    loop {
                        let finished = done_ref.load(Acquire);
                        // Low address below all ranges catches torn `(0, end)` slot visibility.
                        assert!(!set_ref.contains(0x1000, 0x100));
                        assert!(!set_ref.meets(0x1000, 0x100));

                        for k in 0..TOTAL {
                            let base = (k + 1) * STRIDE;
                            let gap = base + LEN + 0x1000;
                            assert!(!set_ref.contains(gap, 0x100));
                            assert!(!set_ref.meets(gap, 0x100));

                            let was_published = published_ref[k].load(Acquire);
                            let has = set_ref.contains(base, LEN);
                            let touches = set_ref.meets(base + LEN / 2, LEN);
                            if was_published {
                                assert!(has, "published range {k} missing from contains");
                                assert!(touches, "published range {k} missing from meets");
                            }
                            if seen[k] {
                                assert!(has, "previously visible range {k} disappeared");
                            }
                            if has {
                                seen[k] = true;
                                // Exact boundaries must never be torn.
                                assert!(set_ref.contains(base, 0));
                                assert!(set_ref.contains(base + LEN - 1, 0));
                                assert!(!set_ref.contains(base + LEN, 0));
                                assert!(!set_ref.meets(base - 0x100, 0x100));
                            }
                        }

                        iter += 1;
                        if finished && iter > 2 {
                            break;
                        }
                        if (iter + r).is_multiple_of(8) {
                            std::thread::yield_now();
                        }
                    }
                    assert!(seen.iter().all(|&ok| ok));
                });
            }

            for w in 0..WRITERS {
                s.spawn(move || {
                    start_ref.wait();
                    for k in (w..TOTAL).step_by(WRITERS) {
                        let base = (k + 1) * STRIDE;
                        assert!(set_ref.add(base, LEN));
                        // Duplicate/sub-range insert under contention must be a no-op.
                        assert!(!set_ref.add(base + 0x100, 0x200));
                        published_ref[k].store(true, Release);
                    }
                    if writers_done_ref.fetch_add(1, Release) + 1 == WRITERS {
                        done_ref.store(true, Release);
                    }
                });
            }
        });

        assert_eq!(set.count.load(Acquire), TOTAL);
        for k in 0..TOTAL {
            let base = (k + 1) * STRIDE;
            assert!(set.contains(base, LEN));
            assert!(set.meets(base + LEN - 1, 0x100));
            assert!(!set.contains(base + LEN, 1));
        }
    }
}

#[test]
fn untake_clears_any_taken_when_last_buffer_released() {
    let base = 0x5555_0000_0000usize;
    assert!(take(base, 0x1000));
    assert!(ANY_TAKEN.load(Acquire));
    assert!(in_taken(base, 0x1000));
    assert!(touches_taken(base + 0x800, 0x1000));
    assert!(untake(base));
    assert!(!in_taken(base, 0x1000));
    assert!(!touches_taken(base, 0x1000));
    // (Not that `ANY_TAKEN` is clear: other tests of this binary take and
    // untake buffers of their own meanwhile.)
}

#[test]
#[ignore = "benchmark"]
fn benchmark_range_set_vs_rwlock() {
    use std::time::Instant;

    let ranges = [
        (0x1_0000_0000usize, 0x4000_0000usize),
        (0x2_0000_0000usize, 0x4000_0000usize),
        (0x3_0000_0000usize, 0x4000_0000usize),
        (0x4_0000_0000usize, 0x4000_0000usize),
    ];
    let old: RwLock<Vec<(usize, usize)>> = RwLock::new(ranges.to_vec());
    let new: RangeSet<HEAP_INLINE> = RangeSet::new();
    for &(b, n) in &ranges {
        new.add(b, n);
    }

    let probes = [
        (0x1_1234_0000usize, 0x1000usize),
        (0x4_2000_0000usize, 0x4000usize),
        (0x9_0000_0000usize, 0x1000usize),
        (0x3_3FFF_F000usize, 0x1000usize),
    ];
    let threads = 8usize;
    let iters = 1_000_000usize;

    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut hits = 0usize;
                for i in 0..iters {
                    let (at, len) = probes[i & 3];
                    let end = at.saturating_add(len.max(1));
                    let ok = old
                        .read()
                        .unwrap()
                        .iter()
                        .any(|&(b, n)| b <= at && end <= b + n);
                    hits += usize::from(ok);
                }
                std::hint::black_box(hits);
            });
        }
    });
    let old_dt = t0.elapsed();

    let t1 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut hits = 0usize;
                for i in 0..iters {
                    let (at, len) = probes[i & 3];
                    hits += usize::from(new.contains(at, len));
                }
                std::hint::black_box(hits);
            });
        }
    });
    let new_dt = t1.elapsed();

    eprintln!(
        "8T x {iters} queries (4 committed heaps): old(RwLock)={:.2} ms -> new(RangeSet)={:.2} ms, speedup={:.2}x",
        old_dt.as_secs_f64() * 1e3,
        new_dt.as_secs_f64() * 1e3,
        old_dt.as_secs_f64() / new_dt.as_secs_f64(),
    );
}

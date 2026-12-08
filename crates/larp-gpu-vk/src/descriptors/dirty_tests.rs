use std::sync::Arc;

use super::SET0_BINDING_COUNT;
use super::dirty::DirtyBits;

type Run = (u32, u32, u32);

const LEN: u32 = 8200;

fn uniform(len: u32) -> DirtyBits {
    DirtyBits::new([len; SET0_BINDING_COUNT])
}

fn drain(bits: &mut DirtyBits) -> (u64, Vec<Run>) {
    let mut out = Vec::new();
    let total = bits.drain_runs(&mut out);
    (total, out)
}

#[test]
fn boundary_slots_emit_exact_single_runs() {
    let slots = [0u32, 63, 64, 4095, 4096, LEN - 1];
    for slot in slots {
        let mut bits = uniform(LEN);
        bits.mark(2, slot, 1);
        assert!(!bits.is_empty(), "slot {slot}");
        let (total, runs) = drain(&mut bits);
        assert_eq!(total, 1, "slot {slot}");
        assert_eq!(runs, vec![(2, slot, 1)], "slot {slot}");
    }
}

#[test]
fn boundary_slots_marked_together_stay_separate_unless_adjacent() {
    let mut bits = uniform(LEN);
    for slot in [0u32, 63, 64, 4095, 4096, LEN - 1] {
        bits.mark(0, slot, 1);
    }
    let (total, runs) = drain(&mut bits);
    assert_eq!(total, 6);
    assert_eq!(
        runs,
        vec![(0, 0, 1), (0, 63, 2), (0, 4095, 2), (0, LEN - 1, 1)]
    );
}

#[test]
fn range_crossing_word_boundaries_is_one_run() {
    let mut bits = uniform(LEN);
    bits.mark(1, 60, 70);
    let (total, runs) = drain(&mut bits);
    assert_eq!(total, 70);
    assert_eq!(runs, vec![(1, 60, 70)]);
}

#[test]
fn range_crossing_summary_block_boundary_is_one_run() {
    let mut bits = uniform(LEN);
    bits.mark(3, 4090, 15);
    let (total, runs) = drain(&mut bits);
    assert_eq!(total, 15);
    assert_eq!(runs, vec![(3, 4090, 15)]);
}

#[test]
fn full_word_aligned_ranges_do_not_overflow_shift() {
    let mut bits = uniform(LEN);
    bits.mark(0, 64, 64);
    bits.mark(1, 0, 128);
    bits.mark(2, 0, LEN);
    let (total, runs) = drain(&mut bits);
    assert_eq!(total, 64 + 128 + u64::from(LEN));
    assert_eq!(runs, vec![(0, 64, 64), (1, 0, 128), (2, 0, LEN)]);
}

#[test]
fn adjacent_separate_marks_coalesce() {
    let mut bits = uniform(LEN);
    bits.mark(4, 63, 1);
    bits.mark(4, 64, 1);
    let (total, runs) = drain(&mut bits);
    assert_eq!(total, 2);
    assert_eq!(runs, vec![(4, 63, 2)]);
}

#[test]
fn adjacent_marks_across_summary_boundary_coalesce() {
    let mut bits = uniform(LEN);
    bits.mark(4, 4095, 1);
    bits.mark(4, 4096, 1);
    let (total, runs) = drain(&mut bits);
    assert_eq!(total, 2);
    assert_eq!(runs, vec![(4, 4095, 2)]);
}

#[test]
fn gap_of_one_slot_keeps_runs_separate() {
    let mut bits = uniform(LEN);
    bits.mark(0, 10, 5);
    bits.mark(0, 16, 5);
    let (total, runs) = drain(&mut bits);
    assert_eq!(total, 10);
    assert_eq!(runs, vec![(0, 10, 5), (0, 16, 5)]);
}

#[test]
fn overlapping_marks_dedupe() {
    let mut bits = uniform(LEN);
    bits.mark(0, 10, 20);
    bits.mark(0, 20, 20);
    bits.mark(0, 10, 20);
    let (total, runs) = drain(&mut bits);
    assert_eq!(total, 30);
    assert_eq!(runs, vec![(0, 10, 30)]);
}

#[test]
fn count_past_len_is_clamped() {
    let mut bits = uniform(100);
    bits.mark(0, 90, 1000);
    bits.mark(1, 99, u32::MAX);
    bits.mark(2, 0, u32::MAX);
    let (total, runs) = drain(&mut bits);
    assert_eq!(total, 10 + 1 + 100);
    assert_eq!(runs, vec![(0, 90, 10), (1, 99, 1), (2, 0, 100)]);
}

#[test]
fn start_saturating_add_does_not_wrap() {
    let mut bits = uniform(100);
    bits.mark(0, 50, u32::MAX);
    let (_, runs) = drain(&mut bits);
    assert_eq!(runs, vec![(0, 50, 50)]);
}

#[test]
fn out_of_range_marks_are_ignored() {
    let mut bits = uniform(100);
    bits.mark(0, 100, 1);
    bits.mark(0, 5000, 10);
    bits.mark(0, u32::MAX, 1);
    bits.mark(SET0_BINDING_COUNT as u32, 0, 1);
    bits.mark(u32::MAX, 0, 1);
    bits.mark(0, 0, 0);
    bits.mark(0, 50, 0);
    assert!(bits.is_empty());
    let (total, runs) = drain(&mut bits);
    assert_eq!(total, 0);
    assert!(runs.is_empty());
}

#[test]
fn zero_length_binding_ignores_marks() {
    let mut counts = [100u32; SET0_BINDING_COUNT];
    counts[3] = 0;
    let mut bits = DirtyBits::new(counts);
    bits.mark(3, 0, 1);
    bits.mark(3, 0, 64);
    assert!(bits.is_empty());
    bits.mark(4, 0, 1);
    let (total, runs) = drain(&mut bits);
    assert_eq!(total, 1);
    assert_eq!(runs, vec![(4, 0, 1)]);
}

#[test]
fn drain_is_idempotent_and_toggles_is_empty() {
    let mut bits = uniform(LEN);
    assert!(bits.is_empty());
    bits.mark(5, 100, 3);
    assert!(!bits.is_empty());
    let mut out = Vec::new();
    assert_eq!(bits.drain_runs(&mut out), 3);
    assert_eq!(out, vec![(5, 100, 3)]);
    assert!(bits.is_empty());
    assert_eq!(bits.drain_runs(&mut out), 0);
    assert!(out.is_empty());
    assert!(bits.is_empty());
    bits.mark(5, 100, 3);
    assert!(!bits.is_empty());
    assert_eq!(bits.drain_runs(&mut out), 3);
    assert_eq!(out, vec![(5, 100, 3)]);
}

#[test]
fn drain_clears_stale_out_contents() {
    let mut bits = uniform(LEN);
    let mut out = vec![(9, 9, 9)];
    assert_eq!(bits.drain_runs(&mut out), 0);
    assert!(out.is_empty());
}

#[test]
fn bindings_drain_ascending_and_never_merge() {
    let mut bits = uniform(LEN);
    for b in (0..SET0_BINDING_COUNT as u32).rev() {
        bits.mark(b, 0, 10);
        bits.mark(b, LEN - 10, 10);
    }
    let (total, runs) = drain(&mut bits);
    assert_eq!(total, SET0_BINDING_COUNT as u64 * 20);
    let expected: Vec<Run> = (0..SET0_BINDING_COUNT as u32)
        .flat_map(|b| [(b, 0, 10), (b, LEN - 10, 10)])
        .collect();
    assert_eq!(runs, expected);
}

#[test]
fn run_ending_at_len_does_not_merge_into_next_binding() {
    let mut bits = uniform(128);
    bits.mark(1, 100, 28);
    bits.mark(2, 0, 4);
    let (_, runs) = drain(&mut bits);
    assert_eq!(runs, vec![(1, 100, 28), (2, 0, 4)]);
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

fn expected_set(counts: &[u32; SET0_BINDING_COUNT]) -> Vec<Vec<bool>> {
    counts.iter().map(|&n| vec![false; n as usize]).collect()
}

#[test]
fn concurrent_marks_lose_and_invent_no_bits() {
    const THREADS: u64 = 16;
    const MARKS: u32 = 100_000;
    let counts: [u32; SET0_BINDING_COUNT] = [9000, 64, 130, 4096, 1, 20_000, 4097];
    let bits = Arc::new(DirtyBits::new(counts));
    let handles: Vec<_> = (0..THREADS)
        .map(|t| {
            let bits = Arc::clone(&bits);
            std::thread::spawn(move || {
                let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ ((t + 1) << 32 | (t + 1)));
                let mut expected = expected_set(&counts);
                for _ in 0..MARKS {
                    let r = rng.next();
                    let binding = if r & 7 == 7 {
                        SET0_BINDING_COUNT as u32 + (r >> 8) as u32 % 3
                    } else {
                        (r >> 8) as u32 % SET0_BINDING_COUNT as u32
                    };
                    let overlap = (r >> 3) & 3 == 0;
                    let r2 = rng.next();
                    let span = if overlap { 20_000 } else { 64 };
                    let start = if overlap {
                        (r2 as u32) % span
                    } else {
                        let band = (t as u32) * 1200;
                        band + (r2 as u32) % span
                    };
                    let count = match (r2 >> 40) % 8 {
                        0 => 0,
                        1 => 1 + ((r2 >> 48) as u32 % 200),
                        2 => u32::MAX,
                        _ => 1 + ((r2 >> 48) as u32 % 6),
                    };
                    bits.mark(binding, start, count);
                    if (binding as usize) < SET0_BINDING_COUNT && count != 0 {
                        let len = counts[binding as usize];
                        if start < len {
                            let end = start.saturating_add(count).min(len);
                            for slot in start..end {
                                expected[binding as usize][slot as usize] = true;
                            }
                        }
                    }
                }
                expected
            })
        })
        .collect();
    let mut expected = expected_set(&counts);
    for handle in handles {
        let part = handle.join().expect("stress thread panicked");
        for (dst, src) in expected.iter_mut().zip(part) {
            for (d, s) in dst.iter_mut().zip(src) {
                *d |= s;
            }
        }
    }
    let mut bits = Arc::try_unwrap(bits).ok().expect("sole owner after join");
    let expected_total: u64 = expected
        .iter()
        .map(|b| b.iter().filter(|&&s| s).count() as u64)
        .sum();
    assert!(expected_total > 0);
    assert!(!bits.is_empty());
    let (total, runs) = drain(&mut bits);
    assert_eq!(total, expected_total, "drain total");
    let mut actual = expected_set(&counts);
    let mut prev: Option<(u32, u32)> = None;
    for &(b, start, len) in &runs {
        assert!(len > 0);
        assert!((b as usize) < SET0_BINDING_COUNT);
        let end = start + len;
        assert!(end <= counts[b as usize], "run past binding len");
        if let Some((pb, pend)) = prev {
            assert!(
                b > pb || (b == pb && start > pend),
                "runs must ascend and be maximal: prev ({pb},{pend}) next ({b},{start})"
            );
        }
        prev = Some((b, end));
        for slot in start..end {
            assert!(
                !actual[b as usize][slot as usize],
                "slot emitted twice: binding {b} slot {slot}"
            );
            actual[b as usize][slot as usize] = true;
        }
    }
    for b in 0..SET0_BINDING_COUNT {
        for slot in 0..counts[b] as usize {
            assert_eq!(
                actual[b][slot], expected[b][slot],
                "binding {b} slot {slot}: lost or spurious bit"
            );
        }
    }
    assert!(bits.is_empty());
    assert_eq!(drain(&mut bits).0, 0);
}

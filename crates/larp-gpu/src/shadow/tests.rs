use super::*;

#[test]
fn snapshot_pool_caps_at_kept_and_rejects_oversized_single_buffers() {
    let _drain = std::mem::take(&mut *POOL.lock().unwrap_or_else(|e| e.into_inner()));
    // Single buffer > 64 MiB must be refused, not kept.
    give_back(Vec::with_capacity(SNAPSHOT_POOL_KEPT + 4096));
    assert!(POOL.lock().unwrap_or_else(|e| e.into_inner()).is_empty());

    // Returning 3 * 30 MiB = 90 MiB keeps total <= 64 MiB (at most 2 buffers = 60 MiB).
    for _ in 0..3 {
        give_back(Vec::with_capacity(30 << 20));
    }
    {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let total: usize = pool.iter().map(Vec::capacity).sum();
        assert!(total <= SNAPSHOT_POOL_KEPT, "total {total} exceeded {SNAPSHOT_POOL_KEPT}");
        assert_eq!(pool.len(), 2);
    }

    // Reuse pops a matching buffer.
    let reused = pooled(20 << 20);
    assert!(reused.capacity() >= (20 << 20));
    assert_eq!(POOL.lock().unwrap_or_else(|e| e.into_inner()).len(), 1);
    drop(reused);
    let _drain = std::mem::take(&mut *POOL.lock().unwrap_or_else(|e| e.into_inner()));
}

/// The memory line's count of windows: each copy once, and apart those
/// the sweep cannot let go, by what keeps them.
#[test]
fn windows_are_counted_once_and_by_what_keeps_them() {
    const MIB: u64 = 1 << 20;
    // Copy, bytes, holders of the `Arc`, references on the host buffer.
    let windows = [
        // Held by the table alone, shown by no slot: the sweep's to take.
        (0x1000, 4 * MIB, 1, 1),
        // A list, a pass or a numbering holds it too.
        (0x2000, 4 * MIB, 2, 1),
        // A view slot shows its buffer.
        (0x3000, 8 * MIB, 1, 2),
        // Both.
        (0x4000, 4 * MIB, 3, 5),
        // The first again, under another key.
        (0x1000, 4 * MIB, 1, 1),
    ];
    assert_eq!(windows_held(windows.into_iter()), [4, 20 * MIB, 2, 8 * MIB, 2, 12 * MIB]);
    assert_eq!(windows_held(std::iter::empty()), [0; 6]);
}

/// A window's place and size follow from the ask alone, so the same
/// memory asked for again finds the same window and the table gains no
/// entry: it grows only with the memory the title's asks reach.
#[test]
fn asks_in_one_window_share_its_key() {
    let first = window_of(0x4000_1000, 0x4000_1001, WINDOW);
    assert_eq!(first, (0x4000_0000, WINDOW));
    assert_eq!(window_of(0x403f_ff00, 0x4040_0000, WINDOW), first);
    // An ask that crosses the window's end takes the next one too,
    // under a key of its own.
    assert_eq!(window_of(0x403f_ff00, 0x4040_0001, WINDOW), (0x4000_0000, 2 * WINDOW));
}

#[test]
fn changed_runs_matches_scalar_across_edge_cases_and_fuzz() {
    // Empty, short, and exact-boundary lengths.
    for len in [0usize, 1, 7, 8, 15, 31, 32, 33, 63, 64, 65, 95, 96, 128, 257] {
        let a = vec![0x5Au8; len];
        let b = vec![0x5Au8; len];
        assert_eq!(changed_runs(&a, &b), changed_runs_scalar(&a, &b));

        let c = vec![0xA5u8; len];
        assert_eq!(changed_runs(&a, &c), changed_runs_scalar(&a, &c));
    }

    // Single-byte diff at every offset 0..72 and unaligned sub-slice offsets 0..32.
    let base = vec![0x11u8; 104];
    for start in 0..32 {
        let a = &base[start..start + 72];
        for pos in 0..72 {
            let mut b = a.to_vec();
            b[pos] ^= 0xFF;
            assert_eq!(changed_runs(a, &b), changed_runs_scalar(a, &b));
            assert_eq!(changed_runs(a, &b), vec![(pos, 1)]);
        }
    }

    // Unequal slice lengths: must stop at min(now.len(), was.len()).
    let short = vec![1u8; 40];
    let long = vec![2u8; 96];
    assert_eq!(changed_runs(&short, &long), changed_runs_scalar(&short, &long));
    assert_eq!(changed_runs(&long, &short), changed_runs_scalar(&long, &short));

    // Deterministic fuzz across 4 KiB buffers with sparse, dense, and alternating runs.
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for case in 0..64 {
        let len = 4096 - (case % 33);
        let mut a = vec![0u8; len];
        for byte in &mut a {
            *byte = (next() & 0xFF) as u8;
        }
        let mut b = a.clone();
        match case % 4 {
            0 => {
                // Sparse 1..64 byte runs.
                for _ in 0..12 {
                    let off = (next() as usize) % len;
                    let run = 1 + ((next() as usize) % 64).min(len - off);
                    for j in off..off + run {
                        b[j] ^= 1;
                    }
                }
            }
            1 => {
                // Alternating equal/diff every few bytes (float-like pattern).
                for j in (0..len).step_by(4) {
                    b[j] ^= 0x0F;
                    if j + 1 < len {
                        b[j + 1] ^= 0xF0;
                    }
                }
            }
            2 => {
                // Long contiguous diff crossing multiple 32-byte boundaries.
                let off = 17 + (case % 31);
                let end = (len - 19).max(off);
                for j in off..end {
                    b[j] = b[j].wrapping_add(1);
                }
            }
            _ => {
                // Identical buffer (hot unchanged-page fast path).
            }
        }
        assert_eq!(changed_runs(&a, &b), changed_runs_scalar(&a, &b));
    }
}

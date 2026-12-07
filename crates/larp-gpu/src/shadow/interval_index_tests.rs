use super::*;

fn test_entry(end: u64) -> Entry {
    Entry { end, shadow: None, taken: false, upload: false, object: None }
}

fn ref_holding(map: &BTreeMap<(u64, usize), u64>, address: u64, end: u64) -> Option<(u64, usize)> {
    map.range(..=(address, usize::MAX)).rev().find(|&(_, &e)| e >= end).map(|(&k, _)| k)
}

fn ref_holding_span(map: &BTreeMap<(u64, usize), u64>, address: u64, end: u64) -> Option<((u64, usize), u64, u64)> {
    let mut from = None;
    let mut passed = 0;
    for (&k, &e) in map.range(..=(address, usize::MAX)).rev() {
        let from = *from.get_or_insert(k.0);
        if e >= end {
            let until = map
                .range((std::ops::Bound::Excluded((address, usize::MAX)), std::ops::Bound::Unbounded))
                .next()
                .map_or(u64::MAX, |(&k, _)| k.0);
            return Some((k, from.max(passed), until));
        }
        passed = passed.max(e);
    }
    None
}

fn ref_view_extent(map: &BTreeMap<(u64, usize), u64>, base: u64, width: u64, read_end: u64) -> u64 {
    if width == 0 || !width.is_multiple_of(16) {
        return width;
    }
    let Some(end) = base.checked_add(width) else { return width };
    if ref_holding(map, base, end).is_some() {
        return width;
    }
    let Some((_, &entry_end)) = map.range((base, 0)..=(base, usize::MAX)).max_by_key(|&(_, &e)| e) else {
        return width;
    };
    let len = entry_end - base;
    if len.next_multiple_of(16) == width && read_end <= entry_end { len } else { width }
}

fn check_tree_invariants(tree: &IntervalTree, expected_len: usize) {
    fn verify(tree: &IntervalTree, idx: u32, lo: Option<(u64, usize)>, hi: Option<(u64, usize)>) -> (u8, u64, usize) {
        if idx == NO_NODE {
            return (0, 0, 0);
        }
        let n = tree.nodes[idx as usize];
        if let Some(l) = lo {
            assert!(n.key > l, "BST left ordering violated");
        }
        if let Some(h) = hi {
            assert!(n.key < h, "BST right ordering violated");
        }
        let (lh, lm, lc) = verify(tree, n.left, lo, Some(n.key));
        let (rh, rm, rc) = verify(tree, n.right, Some(n.key), hi);
        assert!((i32::from(lh) - i32::from(rh)).abs() <= 1, "AVL balance violated");
        assert_eq!(n.height, 1 + lh.max(rh), "AVL height mismatch");
        assert_eq!(n.max_end, n.end.max(lm).max(rm), "max_end augmentation mismatch");
        (n.height, n.max_end, 1 + lc + rc)
    }
    let (_, _, count) = verify(tree, tree.root, None, None);
    assert_eq!(count, expected_len);
    assert_eq!(count + tree.free.len(), tree.nodes.len());
}

#[test]
fn holding_and_holding_span_edge_cases_match_reference() {
    let mut buffers = Buffers::new();
    let mut reference: BTreeMap<(u64, usize), u64> = BTreeMap::new();
    let check = |buffers: &Buffers, reference: &BTreeMap<(u64, usize), u64>, queries: &[(u64, u64)]| {
        check_tree_invariants(&buffers.index, reference.len());
        for &(addr, end) in queries {
            assert_eq!(holding(buffers, addr, end), ref_holding(reference, addr, end), "holding({addr:#x}, {end:#x})");
            assert_eq!(
                holding_span(buffers, addr, end),
                ref_holding_span(reference, addr, end),
                "holding_span({addr:#x}, {end:#x})"
            );
        }
    };

    // Empty map.
    check(&buffers, &reference, &[(0, 0), (0, 1), (0x1000, 0x1001), (u64::MAX, u64::MAX)]);

    // Non-overlapping intervals plus exact boundaries and u64::MAX saturation.
    for (key, end) in [((0x1000, 1), 0x2000), ((0x4000, 2), 0x5000), ((u64::MAX - 0x100, 3), u64::MAX)] {
        buffers.insert(key, test_entry(end));
        reference.insert(key, end);
    }
    check(
        &buffers,
        &reference,
        &[
            (0x0FFF, 0x1000),
            (0x1000, 0x1000),
            (0x1000, 0x2000),
            (0x1000, 0x2001),
            (0x1FFF, 0x2000),
            (0x2000, 0x2001),
            (0x3000, 0x3001),
            (0x4000, 0x5000),
            (0x4000, 0x5001),
            (u64::MAX - 0x100, u64::MAX),
            (u64::MAX, u64::MAX),
            (u64::MAX, 0),
        ],
    );

    // Nested intervals: small inside large (large first, then small, plus reverse order in another range).
    buffers.clear();
    reference.clear();
    for (key, end) in [
        ((0x10_0000, 1), 0x20_0000),
        ((0x12_0000, 2), 0x14_0000),
        ((0x13_0000, 3), 0x13_8000),
        ((0x32_0000, 4), 0x34_0000),
        ((0x30_0000, 5), 0x40_0000),
        // Same start address with multiple resources (largest resource wins when its end fits).
        ((0x50_0000, 10), 0x58_0000),
        ((0x50_0000, 20), 0x52_0000),
        ((0x50_0000, 30), 0x54_0000),
        // Overlapping intervals with staggered starts and ends.
        ((0x60_0000, 1), 0x65_0000),
        ((0x61_0000, 2), 0x63_0000),
        ((0x62_0000, 3), 0x68_0000),
        ((0x64_0000, 4), 0x64_8000),
    ] {
        buffers.insert(key, test_entry(end));
        reference.insert(key, end);
    }
    check(
        &buffers,
        &reference,
        &[
            (0x10_0000, 0x10_0001),
            (0x12_0000, 0x13_0000),
            (0x13_0000, 0x13_8000),
            (0x13_0000, 0x13_8001),
            (0x13_0000, 0x14_0001),
            (0x15_0000, 0x16_0000),
            (0x32_0000, 0x34_0000),
            (0x32_0000, 0x34_0001),
            (0x35_0000, 0x3F_FFFF),
            (0x50_0000, 0x51_0000),
            (0x50_0000, 0x52_0001),
            (0x50_0000, 0x54_0001),
            (0x50_0000, 0x58_0000),
            (0x50_0000, 0x58_0001),
            (0x64_0000, 0x64_8000),
            (0x64_0000, 0x64_8001),
            (0x64_0000, 0x65_0000),
            (0x64_0000, 0x67_0000),
            (0x66_0000, 0x68_0000),
        ],
    );

    // Overwrite same key with shorter and longer ends, then remove entries.
    buffers.insert((0x50_0000, 30), test_entry(0x51_0000));
    reference.insert((0x50_0000, 30), 0x51_0000);
    check(&buffers, &reference, &[(0x50_0000, 0x51_0000), (0x50_0000, 0x51_0001), (0x50_0000, 0x53_0000)]);
    buffers.remove(&(0x50_0000, 10));
    reference.remove(&(0x50_0000, 10));
    buffers.remove(&(0x10_0000, 1));
    reference.remove(&(0x10_0000, 1));
    check(&buffers, &reference, &[(0x13_0000, 0x14_0001), (0x50_0000, 0x52_0000), (0x50_0000, 0x52_0001)]);
}

#[test]
fn holding_and_holding_span_randomized_differential_against_btreemap() {
    let mut buffers = Buffers::new();
    let mut reference: BTreeMap<(u64, usize), u64> = BTreeMap::new();
    let mut seed: u64 = 0x5EED_CAFE_1234_5678;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut keys_pool: Vec<(u64, usize)> = Vec::new();
    for step in 0..20_000 {
        let op = next() % 10;
        if op < 4 {
            let start = match next() % 6 {
                0 => 0,
                1 => u64::MAX - (next() % 32),
                2 => (next() % 16) * 0x1000,
                _ => next() % 0x10_0000,
            };
            let len = match next() % 5 {
                0 => 0,
                1 => 1,
                2 => 16,
                _ => next() % 0x8_0000,
            };
            let end = start.saturating_add(len);
            let res = (next() % 4) as usize;
            let key = (start, res);
            buffers.insert(key, test_entry(end));
            reference.insert(key, end);
            if keys_pool.len() < 1024 {
                keys_pool.push(key);
            }
        } else if op < 6 && !keys_pool.is_empty() {
            let idx = (next() as usize) % keys_pool.len();
            let key = keys_pool.swap_remove(idx);
            buffers.remove(&key);
            reference.remove(&key);
        } else {
            let addr = match next() % 5 {
                0 => 0,
                1 => u64::MAX,
                2 => (next() % 16) * 0x1000,
                _ => next() % 0x12_0000,
            };
            let end = match next() % 4 {
                0 => 0,
                1 => addr,
                2 => addr.saturating_add(1),
                _ => addr.saturating_add(next() % 0x4_0000),
            };
            assert_eq!(holding(&buffers, addr, end), ref_holding(&reference, addr, end), "holding step {step}");
            assert_eq!(
                holding_span(&buffers, addr, end),
                ref_holding_span(&reference, addr, end),
                "holding_span step {step}"
            );
        }
        if step % 1000 == 0 {
            check_tree_invariants(&buffers.index, reference.len());
        }
    }
    check_tree_invariants(&buffers.index, reference.len());
}

#[test]
fn view_extent_and_cache_invalidation_match_reference() {
    let mut buffers = Buffers::new();
    let mut reference: BTreeMap<(u64, usize), u64> = BTreeMap::new();
    let mut cache = ViewExtentCache::new();
    let base = 0x2000_0000u64;

    // Register a 20-byte buffer (padded width = 32 bytes).
    buffers.insert((base, 1), test_entry(base + 20));
    reference.insert((base, 1), base + 20);
    assert_eq!(view_extent_in(&buffers, &mut cache, base, 32, base + 20), 20);
    assert_eq!(view_extent_in(&buffers, &mut cache, base, 32, base + 20), ref_view_extent(&reference, base, 32, base + 20));
    // Cached hit with read_end past the buffer's end keeps padded width.
    assert_eq!(view_extent_in(&buffers, &mut cache, base, 32, base + 24), 32);
    assert_eq!(view_extent_in(&buffers, &mut cache, base, 32, base + 24), ref_view_extent(&reference, base, 32, base + 24));
    // Non-multiple-of-16, zero, and overflow widths return unchanged.
    assert_eq!(view_extent_in(&buffers, &mut cache, base, 0, base), 0);
    assert_eq!(view_extent_in(&buffers, &mut cache, base, 20, base + 20), 20);
    assert_eq!(view_extent_in(&buffers, &mut cache, u64::MAX - 8, 16, u64::MAX), 16);

    // Inserting an enclosing buffer invalidates the cache so width is returned.
    buffers.insert((base - 0x100, 2), test_entry(base + 0x100));
    reference.insert((base - 0x100, 2), base + 0x100);
    assert_eq!(view_extent_in(&buffers, &mut cache, base, 32, base + 20), 32);
    assert_eq!(view_extent_in(&buffers, &mut cache, base, 32, base + 20), ref_view_extent(&reference, base, 32, base + 20));

    // Removing the enclosing buffer invalidates the cache back to cutting to 20.
    buffers.remove(&(base - 0x100, 2));
    reference.remove(&(base - 0x100, 2));
    assert_eq!(view_extent_in(&buffers, &mut cache, base, 32, base + 20), 20);
    assert_eq!(view_extent_in(&buffers, &mut cache, base, 32, base + 20), ref_view_extent(&reference, base, 32, base + 20));

    // Overwriting at the same base invalidates the cache to the updated length.
    buffers.insert((base, 1), test_entry(base + 28));
    reference.insert((base, 1), base + 28);
    assert_eq!(view_extent_in(&buffers, &mut cache, base, 32, base + 28), 28);
    assert_eq!(view_extent_in(&buffers, &mut cache, base, 32, base + 28), ref_view_extent(&reference, base, 32, base + 28));

    // Clearing invalidates the cache so missing base returns padded width.
    buffers.clear();
    reference.clear();
    assert_eq!(view_extent_in(&buffers, &mut cache, base, 32, base + 20), 32);
    assert_eq!(view_extent_in(&buffers, &mut cache, base, 32, base + 20), ref_view_extent(&reference, base, 32, base + 20));

    // End-to-end check on global BUFFERS and thread-local VIEW_EXTENT_CACHE at an isolated address.
    let gbase = 0x7d10_0000_0000u64;
    buffers_mut().insert((gbase, 101), test_entry(gbase + 24));
    assert_eq!(view_extent(gbase, 32, gbase + 24), 24);
    assert_eq!(view_extent(gbase, 32, gbase + 24), 24);
    assert_eq!(view_extent(gbase, 32, gbase + 28), 32);
    buffers_mut().insert((gbase - 0x100, 102), test_entry(gbase + 0x100));
    assert_eq!(view_extent(gbase, 32, gbase + 24), 32);
    buffers_mut().remove(&(gbase - 0x100, 102));
    assert_eq!(view_extent(gbase, 32, gbase + 24), 24);
    buffers_mut().remove(&(gbase, 101));
    assert_eq!(view_extent(gbase, 32, gbase + 24), 32);
}

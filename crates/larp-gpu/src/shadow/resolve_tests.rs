use super::*;

fn shadow(start: u64, len: u64) -> Arc<Shadow> {
    let len = if start.checked_add(len).is_some() { len } else { 0 };
    Arc::new(Shadow::new(larp_gpu_abi::BufferId::from_parts(1, 1), std::ptr::null_mut(), 0, start, len))
}

fn oracle(map: &LooseMap, start: u64, end: u64) -> bool {
    map.range(..(end, 0)).any(|(&(s, n), _)| s.saturating_add(n) > start)
}

fn loose_of(keys: &[(u64, u64)]) -> LooseMap {
    let mut map = LooseMap::new();
    for &(s, n) in keys {
        map.insert((s, n), shadow(s, n));
    }
    map
}

fn agrees(map: &LooseMap, start: u64, end: u64) {
    assert_eq!(map.overlaps(start, end), oracle(map, start, end), "query [{start:#x}, {end:#x})");
}

fn agrees_everywhere(map: &LooseMap, points: &[u64]) {
    for &a in points {
        for &b in points {
            agrees(map, a, b);
        }
    }
}

#[test]
fn empty_map_overlaps_nothing() {
    let map = LooseMap::new();
    assert!(!map.overlaps(0, u64::MAX));
    assert!(!map.overlaps(10, 10));
    assert!(map.is_empty());
}

#[test]
fn single_entry_edges() {
    let map = loose_of(&[(100, 50)]);
    assert!(map.overlaps(100, 101));
    assert!(map.overlaps(149, 150));
    assert!(map.overlaps(0, u64::MAX));
    assert!(!map.overlaps(150, 200));
    assert!(!map.overlaps(0, 100));
    agrees_everywhere(&map, &[0, 99, 100, 101, 149, 150, 151, 1000, u64::MAX]);
}

#[test]
fn adjacent_ranges_do_not_overlap() {
    let map = loose_of(&[(0x1000, 0x1000), (0x3000, 0x1000)]);
    assert!(!map.overlaps(0x2000, 0x3000));
    assert!(!map.overlaps(0x4000, 0x5000));
    assert!(!map.overlaps(0, 0x1000));
    assert!(map.overlaps(0x1fff, 0x3001));
    agrees_everywhere(&map, &[0, 0xfff, 0x1000, 0x1fff, 0x2000, 0x2fff, 0x3000, 0x3fff, 0x4000, u64::MAX]);
}

#[test]
fn partial_and_exact_overlaps() {
    let map = loose_of(&[(0x2000, 0x2000)]);
    assert!(map.overlaps(0x1000, 0x2001));
    assert!(map.overlaps(0x3fff, 0x5000));
    assert!(map.overlaps(0x2000, 0x4000));
    assert!(map.overlaps(0x2800, 0x3000));
    agrees_everywhere(&map, &[0, 0x1000, 0x1fff, 0x2000, 0x2001, 0x3000, 0x3fff, 0x4000, 0x5000]);
}

#[test]
fn nested_ranges_need_the_max_end() {
    let mut keys = vec![(0x1000, 0x100_0000)];
    keys.extend((1..64).map(|i| (0x1000 + i * 0x100, 0x10)));
    let map = loose_of(&keys);
    assert!(map.overlaps(0xff_0000, 0xff_1000));
    assert!(!map.overlaps(0x101_0000, 0x102_0000));
    assert!(!oracle(&map, 0x101_0000, 0x102_0000));
    agrees_everywhere(&map, &[0, 0x1000, 0x1100, 0x1fff, 0x3000, 0xff_ffff, 0x100_1000, 0x100_1001, u64::MAX]);
}

#[test]
fn same_start_with_different_lengths() {
    let mut map = loose_of(&[(0x1000, 0x10), (0x1000, 0x1000), (0x1000, 0x100)]);
    assert!(map.overlaps(0x1800, 0x1900));
    assert!(map.remove(&(0x1000, 0x1000)).is_some());
    assert!(!map.overlaps(0x1800, 0x1900));
    assert!(map.overlaps(0x10ff, 0x1100));
    agrees_everywhere(&map, &[0x0fff, 0x1000, 0x1001, 0x100f, 0x1010, 0x10ff, 0x1100, 0x1800, 0x2000]);
    assert!(map.remove(&(0x1000, 0x100)).is_some());
    assert!(!map.overlaps(0x1010, 0x2000));
    assert!(map.overlaps(0x1000, 0x1001));
}

#[test]
fn zero_length_queries_match_the_scan() {
    let map = loose_of(&[(0x1000, 0x1000), (0x2000, 0), (0x5000, 0x10)]);
    assert!(map.overlaps(0x1800, 0x1800));
    assert!(!map.overlaps(0x2000, 0x2000));
    assert!(!map.overlaps(0x1000, 0x1000));
    agrees_everywhere(&map, &[0, 0x1000, 0x1001, 0x1800, 0x1fff, 0x2000, 0x2001, 0x5000, 0x5010, u64::MAX]);
}

#[test]
fn extreme_addresses_saturate() {
    let map = loose_of(&[(u64::MAX - 0x10, 0x100), (0x1000, u64::MAX)]);
    agrees_everywhere(&map, &[0, 0x1000, 0x2000, u64::MAX - 0x11, u64::MAX - 0x10, u64::MAX - 1, u64::MAX]);
    assert!(map.overlaps(u64::MAX - 1, u64::MAX));
}

#[test]
fn reinsert_replaces_and_remove_is_exact() {
    let mut map = LooseMap::new();
    assert!(map.insert((0x1000, 0x1000), shadow(0x1000, 0x1000)).is_none());
    assert!(map.insert((0x1000, 0x1000), shadow(0x1000, 0x1000)).is_some());
    assert_eq!(map.len(), 1);
    assert!(map.overlaps(0x1000, 0x1001));
    assert!(map.remove(&(0x1000, 0x800)).is_none());
    assert!(map.remove(&(0x2000, 0x1000)).is_none());
    assert!(map.overlaps(0x1000, 0x1001));
    assert!(map.remove(&(0x1000, 0x1000)).is_some());
    assert!(map.remove(&(0x1000, 0x1000)).is_none());
    assert!(!map.overlaps(0, u64::MAX));
    assert!(map.is_empty());
}

#[test]
fn removing_everything_returns_to_empty() {
    let keys: Vec<(u64, u64)> = (0..200).map(|i| (0x10_000 + i * 0x800, 0x400 + (i % 7) * 0x1000)).collect();
    let mut map = loose_of(&keys);
    for (i, key) in keys.iter().enumerate() {
        agrees(&map, 0x10_000 + i as u64 * 0x800, 0x10_000 + i as u64 * 0x800 + 1);
        assert!(map.remove(key).is_some());
    }
    assert!(map.is_empty());
    assert!(!map.overlaps(0, u64::MAX));
}

#[test]
fn random_operations_agree_with_the_scan() {
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut map = LooseMap::new();
    let mut held: Vec<(u64, u64)> = Vec::new();
    for _ in 0..4000 {
        match next() % 8 {
            0..=2 => {
                let start = (next() % 64) * 0x1000;
                let len = match next() % 4 {
                    0 => 0,
                    1 => (next() % 4 + 1) * 0x1000,
                    2 => (next() % 64 + 1) * 0x1000,
                    _ => next() % 0x3000,
                };
                if map.insert((start, len), shadow(start, len)).is_none() {
                    held.push((start, len));
                }
            }
            3 | 4 if !held.is_empty() => {
                let key = held.swap_remove(next() as usize % held.len());
                assert!(map.remove(&key).is_some());
            }
            5 => {
                let key = ((next() % 64) * 0x1000, next() % 0x5000);
                assert_eq!(map.remove(&key).is_some(), {
                    let had = held.contains(&key);
                    held.retain(|k| *k != key);
                    had
                });
            }
            _ => {
                let a = next() % (80 * 0x1000);
                let b = if next() % 4 == 0 { a } else { next() % (80 * 0x1000) };
                agrees(&map, a, b);
                agrees(&map, a.min(b), a.max(b));
            }
        }
        assert_eq!(map.len(), held.len());
    }
    for a in (0..80).map(|i| i * 0x1000) {
        for b in (0..80).map(|i| i * 0x1000 + 1) {
            agrees(&map, a, b);
        }
    }
}

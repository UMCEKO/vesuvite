use super::*;
use std::sync::Barrier;

fn test_shape(len: u64) -> Arc<Shape> {
    let layout = larp_formats::texture::Layout::new(&larp_formats::texture::Desc {
        dimension: larp_formats::texture::Dimension::Tex2d,
        width: 64,
        height: 64,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: larp_formats::texture::Swizzle::SW_64KB_S,
    })
    .unwrap();
    Arc::new(Shape {
        base: 0,
        held: 0,
        levels: 1,
        size: len as usize,
        runs: vec![(0, len)],
        len,
        desc: [0; 14],
        footprints: OnceLock::new(),
        layout,
    })
}

fn test_hosted(sent: u64) -> Arc<Hosted> {
    Arc::new(Hosted {
        desc: HostDesc::default(),
        title: [0; 14],
        made: OnceLock::new(),
        kind: NEW,
        ready: AtomicBool::new(sent > 0),
        sent: AtomicU64::new(sent),
        queued: Default::default(),
        entry_state: Default::default(),
        rest: SHADER_READ,
        #[cfg(feature = "diagnostics")]
        present: std::sync::atomic::AtomicU32::new(crate::texlevels::NEVER_READ),
    })
}

fn test_view(addr: u64, res_tag: u32, clamp_bits: u32) -> (View, [u32; 14]) {
    let mut resource = [0u32; 14];
    resource[0] = 3;
    resource[4] = 64 + res_tag;
    resource[6] = 64;
    resource[7] = (1 << 16) | 1;
    resource[8] = 28;
    let mut desc = [0u32; 16];
    desc[0] = 28;
    desc[1] = 4;
    desc[4] = 0;
    desc[5] = 1;
    desc[7] = clamp_bits;
    desc[10] = addr as u32;
    desc[11] = (addr >> 32) as u32;
    let key = crate::resource::placed_desc_key(&resource);
    (View::Placed(false, resource, desc), key)
}

fn insert_test_entry(reg: &ShardedRegistry, addr: u64, key: [u32; 14], len: u64, hosted: Arc<Hosted>) {
    hosted.enter();
    let entry = Entry {
        key,
        first: 0,
        serial: 1,
        kind: NEW,
        shape: test_shape(len),
        hosted,
        hash: None,
        frame: 0,
        #[cfg(feature = "diagnostics")]
        chain: Default::default(),
    };
    let mut shard = reg.addr_bucket(addr).lock.write().unwrap_or_else(|e| e.into_inner());
    if let Some(old) = shard.insert_entry(addr, entry) {
        old.hosted.leave();
    }
}

fn release_test_range(reg: &ShardedRegistry, start: u64, len: u64) -> (Vec<u64>, Vec<(u64, Arc<Hosted>)>) {
    if len == 0 {
        return (Vec::new(), Vec::new());
    }
    let end = start.saturating_add(len);
    let mut gone = Vec::new();
    let mut unbind = Vec::new();
    if len == 1 {
        let s = addr_shard_idx(start);
        gone.extend(reg.evict_shard(s, start, end, |u, _| unbind.extend(u)));
    } else {
        for s in 0..ADDR_SHARDS {
            gone.extend(reg.evict_shard(s, start, end, |u, _| unbind.extend(u)));
        }
    }
    (gone, unbind)
}

fn verify_registry_invariants(reg: &ShardedRegistry) {
    let mut from_slots: BTreeMap<u64, (u64, usize)> = BTreeMap::new();
    for slot in reg.slots.iter() {
        let s = slot.0.read().unwrap_or_else(|e| e.into_inner());
        for (&h, state) in &s.by_handle {
            assert!(!s.lingering.contains_key(&h), "handle {h:#x} in both by_handle and lingering");
            assert!(
                from_slots.insert(h, (state.shown.address, Arc::as_ptr(&state.hosted) as usize)).is_none(),
                "duplicate handle {h:#x}"
            );
        }
    }
    let mut from_addrs: BTreeMap<u64, (u64, usize)> = BTreeMap::new();
    for bucket in reg.addrs.iter() {
        let a = bucket.0.lock.read().unwrap_or_else(|e| e.into_inner());
        assert_eq!(a.entries.len(), a.ordered_entries.len());
        for &addr in a.entries.keys() {
            assert!(a.ordered_entries.contains(&addr));
        }
        assert_eq!(a.by_address.len(), a.ordered_by_address.len());
        for (&addr, slots) in &a.by_address {
            assert!(a.ordered_by_address.contains(&addr));
            match slots {
                AddressSlots::One(h, hosted) => {
                    assert!(from_addrs.insert(*h, (addr, Arc::as_ptr(hosted) as usize)).is_none());
                }
                AddressSlots::Many(map) => {
                    assert!(!map.is_empty());
                    for (&h, hosted) in map {
                        assert!(from_addrs.insert(h, (addr, Arc::as_ptr(hosted) as usize)).is_none());
                    }
                }
            }
        }
    }
    assert_eq!(from_slots, from_addrs);
}

#[test]
fn o1_forget_slot_overwrite_and_showed_same_fast_path() {
    let reg = Arc::new(ShardedRegistry::new());
    let addr_a = 0x1000_0000u64;
    let addr_b = 0x2000_7000u64;
    let (view_a, key_a) = test_view(addr_a, 1, 0);
    let (view_a_clamp, _) = test_view(addr_a, 1, 1.0f32.to_bits());
    let (view_b, key_b) = test_view(addr_b, 2, 0);
    let hosted_a = test_hosted(1);
    let hosted_b = test_hosted(1);
    insert_test_entry(&reg, addr_a, key_a, 0x4000, hosted_a.clone());
    insert_test_entry(&reg, addr_b, key_b, 0x4000, hosted_b.clone());

    let h1 = 0x5000_0020u64;
    let h2 = 0x5000_0040u64;
    let (_, r1) = reg.judge_hold(h1, 10, &view_a);
    let j1 = r1.ok().expect("first judge_hold");
    assert_eq!(j1.class, SHOWED_NOTHING);
    assert!(!j1.keep);
    assert_eq!(reg.slots_showing(addr_a), vec![h1]);

    // Hold both shard read locks on another thread to prove SHOWED_SAME takes no write locks.
    let entered = Arc::new(Barrier::new(2));
    let release_lock = Arc::new(Barrier::new(2));
    let reader_reg = reg.clone();
    let entered_t = entered.clone();
    let release_t = release_lock.clone();
    let reader = std::thread::spawn(move || {
        let _a = reader_reg.addr_bucket(addr_a).lock.read().unwrap();
        let _s = reader_reg.slot_lock(h1).read().unwrap();
        entered_t.wait();
        release_t.wait();
    });
    entered.wait();
    let (found_same, r_same) = reg.judge_hold(h1, 10, &view_a);
    release_lock.wait();
    reader.join().unwrap();
    assert!(found_same.texture.is_ok());
    let j_same = r_same.ok().expect("showed same fast path");
    assert_eq!(j_same.class, SHOWED_SAME);
    assert!(j_same.early.is_none());
    assert!(!j_same.keep);

    // Same hosted texture with modified view words updates view without dropping by_address.
    let (_, r_clamp) = reg.judge_hold(h1, 11, &view_a_clamp);
    assert_eq!(r_clamp.ok().unwrap().class, SHOWED_SAME);
    assert_eq!(reg.slots_showing(addr_a), vec![h1]);

    // Second slot at addr_a promotes AddressSlots::One -> Many.
    let (_, r2) = reg.judge_hold(h2, 12, &view_a);
    assert_eq!(r2.ok().unwrap().class, SHOWED_NOTHING);
    let mut showing_a = reg.slots_showing(addr_a);
    showing_a.sort_unstable();
    assert_eq!(showing_a, vec![h1, h2]);

    // Overwrite h1 from addr_a to addr_b removes h1 from addr_a in O(1) and moves it to addr_b.
    let (_, r_over) = reg.judge_hold(h1, 13, &view_b);
    assert_eq!(r_over.ok().unwrap().class, SHOWED_COPIED);
    assert_eq!(reg.slots_showing(addr_a), vec![h2]);
    assert_eq!(reg.slots_showing(addr_b), vec![h1]);

    // O(1) forget_slot removes h2 and clears empty addr_a entry; repeated forget is a no-op.
    reg.forget_slot(h2);
    reg.forget_slot(h2);
    reg.forget_slot(0x9999_0000);
    assert!(reg.slots_showing(addr_a).is_empty());
    assert_eq!(reg.slots_showing(addr_b), vec![h1]);

    // Evicting addr_b moves h1 to lingering; forget_slot clears lingering cleanly.
    let (gone, unbind) = release_test_range(&reg, addr_b, 0x1000);
    assert_eq!(gone, vec![addr_b]);
    assert_eq!(unbind.len(), 1);
    assert_eq!(unbind[0].0, h1);
    assert!(reg.slots_showing(addr_b).is_empty());
    reg.forget_slot(h1);
    verify_registry_invariants(&reg);
}

#[test]
fn concurrent_multithreaded_slot_updates_reads_forgets_and_evictions() {
    let reg = Arc::new(ShardedRegistry::new());
    let mut fixtures = Vec::new();
    for i in 0..64u64 {
        let addr = 0x3000_0000 + i * 0x1000;
        let (view, key) = test_view(addr, i as u32, 0);
        let hosted = test_hosted(1);
        insert_test_entry(&reg, addr, key, 0x1000, hosted.clone());
        fixtures.push((addr, view, key, hosted));
    }
    let fixtures = Arc::new(fixtures);
    let mut threads = Vec::new();
    for tid in 0..8u64 {
        let reg = reg.clone();
        let fixtures = fixtures.clone();
        threads.push(std::thread::spawn(move || {
            let mut seed = 0xD1B5_4A32_D192_ED03u64 ^ (tid.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            for iter in 0..8_000u64 {
                let op = next() % 20;
                let handle = 0x4000_0000 + (next() % 128) * 32;
                let idx = (next() % 64) as usize;
                let (addr, ref view, key, ref hosted) = fixtures[idx];
                match op {
                    0..=9 => {
                        let _ = reg.judge_hold(handle, iter + 1, view);
                    }
                    10..=12 => {
                        let _ = reg.lookup(view);
                        let _ = reg.slots_showing(addr);
                    }
                    13..=15 => {
                        reg.forget_slot(handle);
                    }
                    16..=17 => {
                        reg.slot_writing(handle, iter + 1);
                    }
                    18 => {
                        let lo = 0x3000_0000 + (next() % 64) * 0x1000;
                        let len = (next() % 5) * 0x1000;
                        let _ = release_test_range(&reg, lo, len);
                    }
                    _ => {
                        insert_test_entry(&reg, addr, key, 0x1000, hosted.clone());
                    }
                }
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
    verify_registry_invariants(&reg);
}

#[test]
fn range_eviction_parity_against_btreemap_reference() {
    let reg = ShardedRegistry::new();
    let mut ref_entries: BTreeMap<u64, Arc<Hosted>> = BTreeMap::new();
    let mut ref_by_handle: BTreeMap<u64, (u64, Arc<Hosted>)> = BTreeMap::new();
    let mut ref_by_address: BTreeMap<u64, BTreeMap<u64, Arc<Hosted>>> = BTreeMap::new();
    let mut ref_lingering: BTreeMap<u64, Arc<Hosted>> = BTreeMap::new();

    let addrs: Vec<u64> = vec![
        0x1000,
        0x1FFF,
        0x2000,
        0x2001,
        0x3000,
        0x10_0000,
        0x10_0FFF,
        0x10_1000,
        0x20_0000,
        crate::mips::HANDLE | 1,
        crate::mips::HANDLE | 2,
        u64::MAX - 1,
        u64::MAX,
    ];
    let mut views = BTreeMap::new();
    for (i, &addr) in addrs.iter().enumerate() {
        let (view, key) = test_view(addr, i as u32 + 1, 0);
        let hosted = test_hosted(1);
        insert_test_entry(&reg, addr, key, 0x1000, hosted.clone());
        ref_entries.insert(addr, hosted.clone());
        views.insert(addr, (view, hosted));
    }

    // Attach multiple slots per address, including boundary addresses and mip handles.
    let mut next_handle = 0x8000_0000u64;
    for (i, &addr) in addrs.iter().enumerate() {
        let count = (i % 4) + 1;
        let (ref view, ref hosted) = views[&addr];
        for _ in 0..count {
            let h = next_handle;
            next_handle += 32;
            let (_, res) = reg.judge_hold(h, h, view);
            assert!(res.is_ok());
            ref_lingering.remove(&h);
            ref_by_handle.insert(h, (addr, hosted.clone()));
            ref_by_address.entry(addr).or_default().insert(h, hosted.clone());
        }
    }

    // Ranges: empty, exact single-address, boundary [start, end), overlapping, mip handle, u64::MAX tail.
    let ranges: Vec<(u64, u64)> = vec![
        (0x2000, 0),
        (0x2000, 1),
        (0x1FFF, 2),
        (0x1000, 0x2000),
        (0x10_0000, 0x1000),
        (0x10_0FFF, 0x2000),
        (crate::mips::HANDLE | 1, 1),
        (u64::MAX - 1, 1),
        (u64::MAX - 1, 16),
        (0x0, 0x30_0000),
    ];
    for (start, len) in ranges {
        let (mut got_gone, mut got_unbind) = release_test_range(&reg, start, len);
        got_gone.sort_unstable();
        got_unbind.sort_unstable_by_key(|(h, _)| *h);

        let (exp_gone, exp_unbind) = if len == 0 {
            (Vec::new(), Vec::new())
        } else {
            let end = start.saturating_add(len);
            let gone: Vec<u64> = ref_entries.range(start..end).map(|(&a, _)| a).collect();
            for &a in &gone {
                ref_entries.remove(&a);
            }
            let evict_addrs: Vec<u64> = ref_by_address.range(start..end).map(|(&a, _)| a).collect();
            let mut unbind = Vec::new();
            for a in evict_addrs {
                if let Some(slots) = ref_by_address.remove(&a) {
                    for (h, hosted) in slots {
                        if ref_by_handle.remove(&h).is_some() {
                            ref_lingering.insert(h, hosted.clone());
                        }
                        unbind.push((h, hosted));
                    }
                }
            }
            unbind.sort_unstable_by_key(|(h, _)| *h);
            (gone, unbind)
        };

        assert_eq!(got_gone, exp_gone, "evicted entries mismatch for [{start:#x}, +{len:#x})");
        assert_eq!(got_unbind.len(), exp_unbind.len());
        for ((gh, g_arc), (eh, e_arc)) in got_unbind.iter().zip(exp_unbind.iter()) {
            assert_eq!(gh, eh);
            assert!(Arc::ptr_eq(g_arc, e_arc));
        }
        for &addr in &addrs {
            let mut got_slots = reg.slots_showing(addr);
            got_slots.sort_unstable();
            let exp_slots: Vec<u64> =
                ref_by_address.get(&addr).map(|m| m.keys().copied().collect()).unwrap_or_default();
            assert_eq!(got_slots, exp_slots, "slots_showing mismatch at {addr:#x}");
        }
        verify_registry_invariants(&reg);
    }

    // Verify lingering entries match the reference map exactly.
    let mut got_lingering: BTreeMap<u64, usize> = BTreeMap::new();
    for slot in reg.slots.iter() {
        let s = slot.0.read().unwrap();
        for (&h, (_, hosted)) in &s.lingering {
            got_lingering.insert(h, Arc::as_ptr(hosted) as usize);
        }
    }
    let exp_lingering: BTreeMap<u64, usize> =
        ref_lingering.iter().map(|(&h, hosted)| (h, Arc::as_ptr(hosted) as usize)).collect();
    assert_eq!(got_lingering, exp_lingering);
}

#[test]
fn hosted_enter_leave_is_linearizable_across_threads() {
    let hosted = test_hosted(0);
    assert!(!hosted.has_left());
    hosted.enter();
    assert!(!hosted.has_left());
    hosted.enter();
    hosted.leave();
    assert!(!hosted.has_left());
    hosted.leave();
    assert!(hosted.has_left());
    hosted.enter();
    assert!(!hosted.has_left());
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let mut threads = Vec::new();
    for _ in 0..8 {
        let h = Arc::clone(&hosted);
        let b = Arc::clone(&barrier);
        threads.push(std::thread::spawn(move || {
            b.wait();
            for _ in 0..10_000 {
                h.enter();
                assert!(!h.has_left());
                h.leave();
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
    assert!(!hosted.has_left());
    hosted.leave();
    assert!(hosted.has_left());
}

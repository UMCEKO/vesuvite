use super::*;
use crate::descriptor::{View, forget, stage};
use std::sync::atomic::AtomicBool;

#[repr(align(32))]
#[derive(Clone, Copy)]
struct AlignedSlot([u32; 8]);

const NON_VIEW_SLOT: u32 = 31;
const ZERO_SLOT: u32 = 30;
const HANDLE_ZERO: u32 = 99;
const HANDLE_NONE: u32 = 98;
const MADE: u64 = 77;

struct Rig {
    _backing: Vec<AlignedSlot>,
    heap: Box<crate::descriptor::Heap>,
}

impl Rig {
    fn new() -> Self {
        let mut backing = vec![AlignedSlot([0; 8]); 32];
        backing[NON_VIEW_SLOT as usize] = AlignedSlot([0x1234_5678, 1, 7, 0, 0, 0, 0, 0]);
        let mut heap = crate::descriptor::test_view_heap();
        heap.start = backing.as_mut_ptr() as u64;
        Self { _backing: backing, heap }
    }

    fn handle(&self, slot: u32) -> Option<u64> {
        match slot {
            HANDLE_ZERO => Some(0),
            HANDLE_NONE => None,
            _ => self.heap.handle(slot),
        }
    }

    fn cbv(&self, slot: u32, addr: u64) -> u64 {
        let desc = [addr as u32, (addr >> 32) as u32, 256, 0];
        let h = self.handle(slot).unwrap();
        crate::descriptor::create_cbv(std::ptr::null(), std::ptr::from_ref(&desc), h);
        let key = record_key(h);
        assert_eq!(key >> 62, 1, "a constant buffer view names itself");
        key
    }

    fn srv(&self, slot: u32, resource: usize) -> u64 {
        let desc = [3u32; 10];
        let h = self.handle(slot).unwrap();
        crate::descriptor::create_srv(std::ptr::null(), resource as This, std::ptr::from_ref(&desc), h);
        let key = record_key(h);
        assert_ne!(key, 0);
        assert_eq!(key >> 62, 0, "a shader view of a resource is a table entry");
        key
    }

    fn sampler(&self, slot: u32, tag: u32) -> u64 {
        let desc = [tag; 13];
        let h = self.handle(slot).unwrap();
        crate::descriptor::create_sampler(std::ptr::null(), std::ptr::from_ref(&desc), h);
        let key = record_key(h);
        assert_ne!(key, 0);
        key
    }
}

fn slot_of(dst_slot: u32, record_key: u64, base: u64, flags: u8) -> CachedSlot {
    CachedSlot { dst_slot, record_key, made_key: MADE, addr_start: base, addr_end: base + 0x100, flags }
}

fn old_validate(
    cs: &CachedSlot,
    built_seq: u64,
    check_ended: bool,
    check_seq: bool,
    handle_of: &mut impl FnMut(u32) -> Option<u64>,
    host_slot: &mut impl FnMut(u32) -> Option<(u64, bool)>,
) -> bool {
    let Some(h) = handle_of(cs.dst_slot) else {
        return false;
    };
    if check_ended && (cs.flags & SLOT_RESOURCE_VIEW) != 0 {
        let (cur_key, cur_view) = crate::descriptor::view_with_key(h);
        if cur_key != cs.record_key || cur_view.is_none() {
            return false;
        }
    } else if record_key(h) != cs.record_key {
        return false;
    }
    if (cs.flags & SLOT_CHECK_HOST) != 0 {
        let expected_keeps = (cs.flags & SLOT_KEEPS) != 0;
        let Some((cur_made, cur_keeps)) = host_slot(cs.dst_slot) else {
            return false;
        };
        if cur_made != cs.made_key || cur_keeps != expected_keeps {
            return false;
        }
    }
    if check_seq && cs.addr_end > cs.addr_start && stage::met_since(built_seq, (cs.addr_start, cs.addr_end)) {
        return false;
    }
    true
}

fn old_all(
    slots: &[CachedSlot],
    built_seq: u64,
    check_ended: bool,
    check_seq: bool,
    host: Option<(u64, bool)>,
    rig: &Rig,
) -> bool {
    slots.iter().all(|cs| old_validate(cs, built_seq, check_ended, check_seq, &mut |s| rig.handle(s), &mut |_| host))
}

fn new_all(
    slots: &[CachedSlot],
    built_seq: u64,
    check_ended: bool,
    check_seq: bool,
    host: Option<(u64, bool)>,
    rig: &Rig,
) -> bool {
    validate_slots(slots, built_seq, check_ended, check_seq, |s| rig.handle(s), |_| host)
}

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn validate_cached_slot_matches_the_decoding_predicate() {
    const FAKE: usize = 0xD5F1_0000_1000;
    const BASE: u64 = 0x7C10_0000_0000;
    let rig = Rig::new();
    let alive_constant = rig.cbv(0, 0x4000_0000);
    let alive_entry = rig.srv(1, FAKE);
    let released = rig.srv(2, FAKE + 1);
    let rewritten = rig.srv(3, FAKE + 2);
    let sampler = rig.sampler(4, 0x5A3B_1001);
    let view_key_at_non_view = alive_entry;
    forget(FAKE + 1);
    let rewritten_to = {
        let key = rig.srv(3, FAKE + 3);
        assert_ne!(key, rewritten);
        key
    };
    assert_ne!(rewritten_to, 0);
    assert_eq!(record_key(rig.handle(NON_VIEW_SLOT).unwrap()), 0);
    assert_eq!(record_key(rig.handle(ZERO_SLOT).unwrap()), 0);

    let cases: Vec<(&str, u32, u64, Option<bool>)> = vec![
        ("alive constant", 0, alive_constant, Some(true)),
        ("alive entry", 1, alive_entry, Some(true)),
        ("released entry", 2, released, None),
        ("rewritten entry", 3, rewritten, Some(false)),
        ("sampler", 4, sampler, Some(true)),
        ("non-view tag, view key", NON_VIEW_SLOT, view_key_at_non_view, Some(false)),
        ("non-view tag, zero key", NON_VIEW_SLOT, 0, None),
        ("zeroed record, zero key", ZERO_SLOT, 0, None),
        ("handle 0, zero key", HANDLE_ZERO, 0, None),
        ("no handle", HANDLE_NONE, alive_entry, Some(false)),
    ];
    let hosts = [
        (0, Some((MADE, true))),
        (SLOT_CHECK_HOST | SLOT_KEEPS, Some((MADE, true))),
        (SLOT_CHECK_HOST | SLOT_KEEPS, Some((MADE + 1, true))),
        (SLOT_CHECK_HOST, Some((MADE, true))),
        (SLOT_CHECK_HOST, None),
    ];
    let mut compared = 0;
    for phase in 0..2u64 {
        let built_seq = stage::seq();
        let base = BASE + phase * 0x1_0000_0000;
        if phase == 1 {
            stage::changed(base + 0x1000 + 0x10, base + 0x1000 + 0x20);
        }
        for (i, &(name, dst, key, _)) in cases.iter().enumerate() {
            for flags in [0, SLOT_RESOURCE_VIEW, SLOT_RESOURCE_VIEW | SLOT_BUFFER] {
                for &(host_flags, host) in &hosts {
                    let cs = slot_of(dst, key, base + 0x1000 * i as u64, flags | host_flags);
                    for check_ended in [false, true] {
                        for check_seq in [false, true] {
                            let want = old_validate(&cs, built_seq, check_ended, check_seq, &mut |s| rig.handle(s), &mut |_| host);
                            let got = validate_cached_slot(&cs, built_seq, check_ended, check_seq, &mut |s| rig.handle(s), &mut |_| host);
                            assert_eq!(got, want, "{name} flags {:#x} host {host:?} ended {check_ended} seq {check_seq} phase {phase}", cs.flags);
                            let batch = new_all(&[cs], built_seq, check_ended, check_seq, host, &rig);
                            assert_eq!(batch, want, "{name} through validate_slots");
                            compared += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(compared, 2 * cases.len() * 3 * hosts.len() * 4);

    let built_seq = stage::seq();
    let verdict = |dst: u32, key: u64, flags: u8, check_ended: bool| {
        let cs = slot_of(dst, key, BASE + 0x40_0000_0000, flags);
        old_validate(&cs, built_seq, check_ended, false, &mut |s| rig.handle(s), &mut |_| None)
    };
    for &(name, dst, key, want) in &cases {
        if let Some(want) = want {
            assert_eq!(verdict(dst, key, SLOT_RESOURCE_VIEW, true), want, "{name}");
        }
    }
    assert!(!verdict(2, released, SLOT_RESOURCE_VIEW, true), "a released entry fails the ended check");
    assert!(verdict(2, released, SLOT_RESOURCE_VIEW, false), "and passes without it, as before");
    assert!(!verdict(ZERO_SLOT, 0, SLOT_RESOURCE_VIEW, true), "a zero key is no view");
    assert!(verdict(ZERO_SLOT, 0, 0, true), "a zero key matches a zero record without the flag");
    assert!(!verdict(HANDLE_ZERO, 0, SLOT_RESOURCE_VIEW, true));
    forget(FAKE);
    forget(FAKE + 2);
    forget(FAKE + 3);
}

#[test]
fn span_hull_covers_the_spans_and_ignores_empty_ones() {
    let at = |start: u64, end: u64| CachedSlot { dst_slot: 0, record_key: 0, made_key: 0, addr_start: start, addr_end: end, flags: 0 };
    assert_eq!(span_hull(&[]), None);
    assert_eq!(span_hull(&[at(0, 0), at(50, 40)]), None);
    assert_eq!(span_hull(&[at(100, 200)]), Some((100, 200)));
    assert_eq!(span_hull(&[at(500, 600), at(0, 0), at(100, 200), at(7, 7)]), Some((100, 600)));
}

#[test]
fn hull_hit_outside_every_slot_still_validates() {
    const BASE: u64 = 0x7C20_0000_0000;
    let rig = Rig::new();
    let k0 = rig.cbv(0, 0x4000_0000);
    let k1 = rig.cbv(1, 0x4000_1000);
    let slots = [
        CachedSlot { dst_slot: 0, record_key: k0, made_key: MADE, addr_start: BASE, addr_end: BASE + 0x10, flags: SLOT_BUFFER },
        CachedSlot { dst_slot: 1, record_key: k1, made_key: MADE, addr_start: BASE + 0x1000, addr_end: BASE + 0x1010, flags: SLOT_BUFFER },
    ];
    let built_seq = stage::seq();
    assert_eq!(span_hull(&slots), Some((BASE, BASE + 0x1010)));
    for check_ended in [false, true] {
        assert!(new_all(&slots, built_seq, check_ended, true, None, &rig));
    }
    stage::changed(BASE + 0x500, BASE + 0x510);
    assert!(stage::met_since(built_seq, (BASE, BASE + 0x1010)), "the change lies inside the hull");
    assert!(old_all(&slots, built_seq, false, true, None, &rig));
    assert!(new_all(&slots, built_seq, false, true, None, &rig), "and meets no slot");
    stage::changed(BASE + 0x100f, BASE + 0x1011);
    assert!(!old_all(&slots, built_seq, false, true, None, &rig));
    assert!(!new_all(&slots, built_seq, false, true, None, &rig));
    assert!(new_all(&slots, built_seq, false, false, None, &rig), "the sequence check is off");
    assert!(new_all(&slots[..1], built_seq, false, true, None, &rig), "the first slot alone is still whole");
    assert!(!new_all(&slots[1..], built_seq, false, true, None, &rig));
}

#[test]
fn validate_slots_equals_the_per_slot_oracle_over_random_ranges() {
    const FAKE: usize = 0xD5F2_0000_1000;
    const BASE: u64 = 0x7C30_0000_0000;
    let rig = Rig::new();
    let mut keys: Vec<u64> = (0..7).map(|i| rig.cbv(i, 0x4000_0000 + 0x1000 * u64::from(i))).collect();
    keys.push(rig.srv(7, FAKE));
    forget(FAKE);
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let (mut passed, mut failed, mut hull_only) = (0, 0, 0);
    for _ in 0..400 {
        let n = 1 + xorshift(&mut rng) % 6;
        let slots: Vec<CachedSlot> = (0..n)
            .map(|_| {
                let which = (xorshift(&mut rng) % 8) as usize;
                let start = BASE + xorshift(&mut rng) % 0x4000;
                let len = xorshift(&mut rng) % 0x200;
                let (addr_start, addr_end) = match xorshift(&mut rng) % 6 {
                    0 => (start, start),
                    1 => (start + len, start),
                    _ => (start, start + len + 1),
                };
                let flags = if xorshift(&mut rng) % 3 == 0 { SLOT_BUFFER } else { SLOT_BUFFER | SLOT_RESOURCE_VIEW };
                CachedSlot { dst_slot: which as u32, record_key: keys[which], made_key: MADE, addr_start, addr_end, flags }
            })
            .collect();
        let built_seq = stage::seq();
        for _ in 0..xorshift(&mut rng) % 4 {
            let lo = BASE - 0x100 + xorshift(&mut rng) % 0x4400;
            stage::changed(lo, lo + xorshift(&mut rng) % 0x300);
        }
        let flip = xorshift(&mut rng);
        let (check_ended, check_seq) = (flip & 1 != 0, flip & 2 != 0);
        let want = old_all(&slots, built_seq, check_ended, check_seq, None, &rig);
        let got = new_all(&slots, built_seq, check_ended, check_seq, None, &rig);
        assert_eq!(got, want, "slots {slots:?} ended {check_ended} seq {check_seq}");
        if got {
            passed += 1;
            if check_seq && span_hull(&slots).is_some_and(|hull| stage::met_since(built_seq, hull)) {
                hull_only += 1;
            }
        } else {
            failed += 1;
        }
    }
    assert!(passed > 20 && failed > 20, "both outcomes occur: {passed} passed, {failed} failed");
    assert!(hull_only > 0, "a change inside a hull that no slot meets occurs");
}

#[test]
fn cross_thread_forget_and_change_invalidate_only_what_they_name() {
    const FAKE: usize = 0xD5F3_0000_1000;
    const RANGE_A: (u64, u64) = (0x7C40_0000_0000, 0x7C40_0000_1000);
    const RANGE_B: (u64, u64) = (0x7C40_1000_0000, 0x7C40_1000_1000);
    let rig = Rig::new();
    let ka = rig.cbv(0, 0x4000_0000);
    let kb = rig.cbv(1, 0x4000_1000);
    let kc = rig.srv(2, FAKE);
    let flags = SLOT_BUFFER | SLOT_RESOURCE_VIEW;
    let a = CachedSlot { dst_slot: 0, record_key: ka, made_key: MADE, addr_start: RANGE_A.0, addr_end: RANGE_A.1, flags };
    let b = CachedSlot { dst_slot: 1, record_key: kb, made_key: MADE, addr_start: RANGE_B.0, addr_end: RANGE_B.1, flags };
    let c = CachedSlot { dst_slot: 2, record_key: kc, made_key: MADE, addr_start: 0, addr_end: 0, flags };
    let sets: [&[CachedSlot]; 4] = [&[a], &[b], &[c], &[a, b, c]];
    let built_seq = stage::seq();
    let validate = |set: &[CachedSlot]| new_all(set, built_seq, true, true, None, &rig);
    assert!(sets.iter().all(|set| validate(set)));

    let done = AtomicBool::new(false);
    let mut was_whole = [true; 4];
    let mut rounds = 0;
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for i in 0..300u64 {
                let at = RANGE_A.0 + (i % 16) * 0x40;
                stage::changed(at, at + 0x20);
                if i == 150 {
                    forget(FAKE);
                }
                if i % 8 == 0 {
                    std::thread::yield_now();
                }
            }
            done.store(true, Ordering::Release);
        });
        loop {
            let finished = done.load(Ordering::Acquire);
            for (i, set) in sets.iter().enumerate() {
                let whole = validate(set);
                assert!(!whole || was_whole[i], "set {i} validated again after it failed");
                was_whole[i] = whole;
            }
            assert!(was_whole[1], "the untouched slot stays whole");
            rounds += 1;
            if finished {
                break;
            }
        }
    });
    assert!(rounds > 0);
    assert_eq!(was_whole, [false, true, false, false]);
    for set in sets {
        assert_eq!(validate(set), old_all(set, built_seq, true, true, None, &rig));
    }
    assert!(new_all(&[c], built_seq, false, true, None, &rig), "released only matters to the ended check");
    assert!(!new_all(&[a, c], built_seq, true, false, None, &rig), "c was released");
    assert!(!old_all(&[a, c], built_seq, true, false, None, &rig));
    assert!(new_all(&[a, b], built_seq, true, false, None, &rig));
}

#[test]
fn view_facts_agree_with_the_direct_calls() {
    let mut buffer_desc = [0u32; 16];
    buffer_desc[4] = 2;
    buffer_desc[6] = 4;
    buffer_desc[7] = 16;
    buffer_desc[10] = 0x4000_0000;
    let mut texture_desc = [0u32; 16];
    texture_desc[10] = 0x5000_0000;
    let mut resource_buffer = [0u32; 14];
    resource_buffer[0] = 1;
    let mut resource_texture = [0u32; 14];
    resource_texture[0] = 2;
    let mut structure = [0u32; 10];
    structure[1] = 11;
    structure[4] = 0x6000_0000;
    let mut plain = [0u32; 10];
    plain[1] = 4;

    // (name, view, structure, constant, trivial refresh, span)
    let cases: Vec<(&str, View, bool, bool, bool, (u64, u64))> = vec![
        ("placed buffer", View::Placed(false, resource_buffer, buffer_desc), false, false, false, (0x4000_0020, 0x4000_0060)),
        ("placed texture", View::Placed(false, resource_texture, texture_desc), false, false, false, (0x5000_0000, 0x5000_0001)),
        ("constant", View::Constant(0x4000_0000, 256), false, true, false, (0x4000_0000, 0x4000_0100)),
        ("constant without resource", View::Constant(0, 256), false, true, true, (0, 0)),
        ("sampler", View::Sampler([0x5A3B_2001; 13]), false, false, true, (0, 0)),
        ("console sampler", View::ConsoleSampler([0x5A3B_2002; 27]), false, false, true, (0, 0)),
        ("structure shader view", View::Shader(0, Some(structure)), true, false, true, (0, 0)),
        ("plain shader view", View::Shader(0, Some(plain)), false, false, true, (0, 0)),
        ("shader view without description", View::Shader(0, None), false, false, true, (0, 0)),
        ("unordered view without resource", View::Unordered(0, 0, None), false, false, true, (0, 0)),
    ];
    for (name, view, structure, constant, trivial_refresh, span) in cases {
        let facts = view_facts(&view);
        let mut flags = 0;
        if is_resource_view(&view) {
            flags |= SLOT_RESOURCE_VIEW;
        }
        if view.is_buffer() {
            flags |= SLOT_BUFFER;
        }
        assert_eq!(facts.flags, flags, "{name}");
        assert_eq!((facts.addr_start, facts.addr_end), view_span(&view), "{name}");
        assert_eq!((facts.addr_start, facts.addr_end), span, "{name} span");
        assert_eq!(facts.structure, structure, "{name} structure");
        assert_eq!(facts.constant, constant, "{name} constant");
        assert_eq!(facts.trivial_refresh, trivial_refresh, "{name} trivial refresh");
        let kept = cached_slot_from(&facts, 3, 5, 9, true, true);
        assert_eq!((kept.dst_slot, kept.record_key, kept.made_key), (3, 5, 9), "{name}");
        assert_eq!(kept.flags, facts.flags | SLOT_CHECK_HOST | SLOT_KEEPS, "{name}");
        assert_eq!((kept.addr_start, kept.addr_end), span, "{name}");
        assert_eq!(cached_slot_from(&facts, 3, 5, 9, false, false).flags, facts.flags, "{name}");
        assert_eq!(cached_slot_from(&facts, 3, 5, 9, false, true).flags, facts.flags | SLOT_CHECK_HOST, "{name}");
    }
    assert_eq!(view_facts(&View::Placed(false, resource_buffer, buffer_desc)).flags, SLOT_BUFFER);
    assert_eq!(view_facts(&View::Constant(0x4000_0000, 256)).flags, SLOT_BUFFER);
    assert_eq!(view_facts(&View::Sampler([0; 13])).flags, 0);
}

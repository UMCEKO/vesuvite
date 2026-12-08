use super::*;
use crate::descriptor::View;

#[repr(align(32))]
#[derive(Clone, Copy)]
struct AlignedSlot([u32; 8]);

const HEAP: usize = 0x7AB1_E000;
const HOST_COUNT: u32 = 32;
const DIRECT: u32 = 5;
const OVERFLOW: u32 = 40;
const TITLE_NULL: u32 = 1_000;
const OTHER: u64 = 0xDEAD_0000_0001;

const MIRROR: u8 = 1 << 0;
const FAILED: u8 = 1 << 1;
const REFRESH: u8 = 1 << 2;
const CBV: u8 = 1 << 3;
const DYN: u8 = 1 << 4;

/// The record key of the view `write` records in a fresh 32-byte slot.
fn recorded(write: impl FnOnce(u64)) -> u64 {
    let mut slot = AlignedSlot([0; 8]);
    let handle = std::ptr::from_mut(&mut slot) as u64;
    write(handle);
    assert_eq!(slot.0[0], crate::descriptor::VIEW_TAG);
    record_key(handle)
}

fn sampler_key(n: u32) -> u64 {
    let desc = [n; 13];
    recorded(|h| crate::descriptor::create_sampler(std::ptr::null(), std::ptr::from_ref(&desc), h))
}

fn srv_key(resource: usize, desc: Option<[u32; 10]>) -> u64 {
    let ptr = desc.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    recorded(|h| crate::descriptor::create_srv(std::ptr::null(), resource as This, ptr, h))
}

fn cbv_key(addr: u64, size: u32) -> u64 {
    let desc = [addr as u32, (addr >> 32) as u32, size, 0];
    recorded(|h| crate::descriptor::create_cbv(std::ptr::null(), std::ptr::from_ref(&desc), h))
}

fn structure_desc() -> [u32; 10] {
    let mut d = [0; 10];
    (d[1], d[4]) = (11, 0x5000);
    d
}

fn buffer_desc() -> [u32; 10] {
    let mut d = [0; 10];
    (d[1], d[6], d[7]) = (1, 4, 16);
    d
}

fn placed(unordered: bool, kind: u32, addr: u64) -> View {
    let mut resource = [0u32; 14];
    (resource[0], resource[4]) = (kind, 0x1000);
    let mut desc = [0u32; 16];
    desc[1] = if kind == 1 { 1 } else { 4 };
    if unordered {
        (desc[4], desc[5]) = (64, 16);
    } else {
        (desc[6], desc[7]) = (64, 16);
    }
    (desc[10], desc[11]) = (addr as u32, (addr >> 32) as u32);
    View::Placed(unordered, resource, desc)
}

/// Views whose facts need no title resource object.
fn views() -> Vec<View> {
    vec![
        View::Sampler([0x7AB0_0003; 13]),
        View::ConsoleSampler([4; 27]),
        View::Shader(0, None),
        View::Shader(0, Some(buffer_desc())),
        View::Shader(0, Some(structure_desc())),
        View::Unordered(0, 0, None),
        View::Unordered(0, 0x7AB0, Some(buffer_desc())),
        placed(false, 1, 0x2000_0000),
        placed(true, 1, 0x2100_0000),
        placed(false, 3, 0x2200_0000),
        placed(true, 3, 0x2300_0000),
        placed(false, 1, 0),
        View::Constant(0, 0x4010),
        View::Constant(0x8000, 256),
        View::Constant(0x1_0000, 0),
        View::Constant((1 << 47) | 0x1000, 256),
    ]
}

/// The host slot, seen sets, caches and outcomes of mirroring, refreshing and allocating that the slow path meets.
#[derive(Clone, Copy, Debug, Default)]
struct World {
    made: u64,
    keeps: bool,
    remade: (u64, bool),
    mirror_ok: bool,
    failed: bool,
    seen_rw: bool,
    seen_ro: bool,
    stores: bool,
    refreshed_ok: bool,
    overflow: Option<u32>,
    dynamic: Option<u32>,
    reusable: bool,
}

#[derive(Debug, PartialEq)]
struct Slow {
    effects: u8,
    slot: u32,
    cs: Option<CachedSlot>,
    verifiable: bool,
}

struct Run<'a> {
    w: &'a World,
    made: u64,
    keeps: bool,
    effects: u8,
}

impl<'a> Run<'a> {
    fn new(w: &'a World) -> Self {
        Self { w, made: w.made, keeps: w.keeps, effects: 0 }
    }

    fn mirror(&mut self) -> bool {
        self.effects |= MIRROR;
        (self.made, self.keeps) = self.w.remade;
        self.w.mirror_ok
    }

    /// `refresh_view`'s early returns (`refresh.rs:5-23`); anything past them is an effect.
    fn refresh(&mut self, key: u64, view: &View) -> bool {
        if trivial_refresh(view) {
            return true;
        }
        if key != 0 && (self.w.seen_rw || (!self.w.stores && self.w.seen_ro)) {
            return true;
        }
        self.effects |= REFRESH;
        self.w.refreshed_ok
    }

    fn done(self, slot: u32, cs: Option<CachedSlot>, verifiable: bool) -> Slow {
        Slow { effects: self.effects, slot, cs, verifiable }
    }
}

fn trivial_refresh(view: &View) -> bool {
    matches!(
        view,
        View::Sampler(_)
            | View::ConsoleSampler(_)
            | View::Constant(0, _)
            | View::Constant(_, 0)
            | View::Shader(0, _)
            | View::Unordered(0, _, _)
    )
}

fn plain_cs(dst_slot: u32, key: u64, view: &View, made_key: u64, host_flags: u8) -> CachedSlot {
    let (addr_start, addr_end) = view_span(view);
    let mut flags = host_flags;
    if is_resource_view(view) {
        flags |= SLOT_RESOURCE_VIEW;
    }
    if view.is_buffer() {
        flags |= SLOT_BUFFER;
    }
    CachedSlot { dst_slot, record_key: key, made_key, addr_start, addr_end, flags }
}

/// Oracle: `resolve_table_slot` as it was before the fast path (`tables.rs:116-292` at `018c3af`).
fn slow_listed(key: u64, view: Option<&View>, dst_slot: u32, w: &World) -> Slow {
    let mut run = Run::new(w);
    let Some(view) = view else {
        if dst_slot < HOST_COUNT && run.made != 0 {
            let _ = run.mirror();
        }
        let cs = if dst_slot < HOST_COUNT {
            let flags = SLOT_CHECK_HOST | if run.keeps { SLOT_KEEPS } else { 0 };
            CachedSlot { dst_slot, record_key: key, made_key: run.made, addr_start: 0, addr_end: 0, flags }
        } else {
            CachedSlot { dst_slot, record_key: key, made_key: 0, addr_start: 0, addr_end: 0, flags: 0 }
        };
        return run.done(TITLE_NULL, Some(cs), true);
    };
    if let View::Constant(addr, size) = *view {
        if addr >= 0x10000 && size > 0 {
            run.effects |= CBV;
            return run.done(TITLE_NULL, None, true);
        }
        let cs = CachedSlot { dst_slot, record_key: key, made_key: 0, addr_start: 0, addr_end: 0, flags: 0 };
        return run.done(TITLE_NULL, Some(cs), true);
    }
    let is_structure = crate::descriptor::structure_address(view).is_some();
    if dst_slot < HOST_COUNT {
        if (run.made != key || key == 0) && (key == 0 || !w.failed) {
            let mirrored = run.mirror();
            if key != 0 && (!mirrored || run.made != key) {
                run.effects |= FAILED;
            }
        }
        let ok_refresh = run.refresh(key, view);
        let (made_key, keeps) = (run.made, run.keeps);
        let is_null = made_key == 0 && !keeps;
        let consistent = is_null || made_key == key;
        let cacheable = !is_structure && ok_refresh && key != 0 && consistent;
        let slot_out = if is_null { TITLE_NULL } else { dst_slot };
        let cs = plain_cs(dst_slot, key, view, made_key, SLOT_CHECK_HOST | if keeps { SLOT_KEEPS } else { 0 });
        return run.done(slot_out, cacheable.then_some(cs), true);
    }
    let ok_refresh = run.refresh(key, view);
    let cs = plain_cs(dst_slot, key, view, 0, 0);
    if key != 0
        && !is_structure
        && let Some(cached) = w.overflow
    {
        return run.done(cached, ok_refresh.then_some(cs), true);
    }
    if let Some(dyn_slot) = w.dynamic {
        run.effects |= DYN;
        let cacheable = !is_structure && ok_refresh && key != 0 && w.reusable;
        return run.done(dyn_slot, cacheable.then_some(cs), true);
    }
    run.done(TITLE_NULL, None, true)
}

/// Oracle: the non-`lists` entry loop as it was before the fast path (`tables.rs:576-643` at `018c3af`).
fn slow_unlisted(key: u64, view: Option<&View>, dst_slot: u32, w: &World) -> Slow {
    let mut run = Run::new(w);
    let direct = dst_slot < HOST_COUNT;
    let Some(view) = view else {
        if direct && run.made != 0 {
            let _ = run.mirror();
        }
        let flags = SLOT_CHECK_HOST | if run.keeps { SLOT_KEEPS } else { 0 };
        let cs = CachedSlot { dst_slot, record_key: key, made_key: run.made, addr_start: 0, addr_end: 0, flags };
        return run.done(dst_slot, direct.then_some(cs), true);
    };
    let constant = matches!(view, View::Constant(..));
    if direct && (run.made != key || key == 0) && (key == 0 || !w.failed) {
        let mirrored = run.mirror();
        let failed = !mirrored || if constant { run.made == 0 && !run.keeps } else { run.made != key };
        if key != 0 && failed {
            run.effects |= FAILED;
        }
    }
    let ok_refresh = run.refresh(key, view);
    let made_key = if direct { run.made } else { 0 };
    let keeps = direct && run.keeps;
    let uncached_cbv = constant && made_key == 0 && keeps;
    if direct
        && ok_refresh
        && key != 0
        && !uncached_cbv
        && crate::descriptor::structure_address(view).is_none()
        && (made_key == key || (made_key == 0 && !keeps))
    {
        let cs = plain_cs(dst_slot, key, view, made_key, SLOT_CHECK_HOST | if keeps { SLOT_KEEPS } else { 0 });
        return run.done(dst_slot, Some(cs), true);
    }
    run.done(dst_slot, None, false)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Memo {
    Empty,
    Noted,
    Forced,
}

fn state_for(key: u64, view: Option<&View>, memo: Memo, dst_slot: u32, w: &World) -> State {
    let mut state = State::default();
    match (memo, view) {
        (Memo::Noted, Some(v)) => {
            state.note_view_facts(key, v);
        }
        (Memo::Forced, Some(v)) => {
            state.view_facts.insert(key, view_facts(v));
        }
        _ => {}
    }
    if w.seen_rw {
        state.seen_refresh_rw.insert(key);
    }
    if w.seen_ro {
        state.seen_refresh_ro.insert(key);
    }
    if let Some(cached) = w.overflow {
        state.overflow_slots.insert((HEAP, dst_slot, key), cached);
    }
    if w.failed {
        state.failed_mirrors.insert((HEAP, dst_slot, key));
    }
    state
}

fn fast(state: &State, key: u64, dst_slot: u32, w: &World) -> Option<(u32, CachedSlot)> {
    state.fast_slot(key, dst_slot, HOST_COUNT, || w.made, || w.keeps, HEAP, w.stores)
}

/// A fast answer must be the slow path's, with nothing mirrored, refreshed or allocated.
fn assert_listed_agrees(state: &State, key: u64, view: Option<&View>, dst_slot: u32, w: &World) -> bool {
    let Some((slot, cs)) = fast(state, key, dst_slot, w) else {
        return false;
    };
    let slow = slow_listed(key, view, dst_slot, w);
    assert_eq!(slow, Slow { effects: 0, slot, cs: Some(cs), verifiable: true }, "key {key:#x} {view:?} {w:?}");
    true
}

fn assert_unlisted_agrees(state: &State, key: u64, view: Option<&View>, w: &World) -> bool {
    let Some((slot, cs)) = fast(state, key, DIRECT, w) else {
        return false;
    };
    assert_eq!(slot, DIRECT);
    let slow = slow_unlisted(key, view, DIRECT, w);
    assert_eq!(slow, Slow { effects: 0, slot, cs: Some(cs), verifiable: true }, "key {key:#x} {view:?} {w:?}");
    true
}

fn live_view(key: u64) -> View {
    assert!(crate::descriptor::key_alive(key), "key {key:#x}");
    crate::descriptor::view_of_key(key).expect("live key")
}

#[test]
fn fast_hit_is_the_slow_result_for_a_made_direct_slot() {
    let key = sampler_key(0x7AB0_0010);
    let view = live_view(key);
    let w = World { made: key, keeps: true, ..World::default() };
    let state = state_for(key, Some(&view), Memo::Noted, DIRECT, &w);
    let expected = CachedSlot {
        dst_slot: DIRECT,
        record_key: key,
        made_key: key,
        addr_start: 0,
        addr_end: 0,
        flags: SLOT_CHECK_HOST | SLOT_KEEPS,
    };
    assert_eq!(fast(&state, key, DIRECT, &w), Some((DIRECT, expected)));
    assert!(assert_listed_agrees(&state, key, Some(&view), DIRECT, &w));
    assert!(assert_unlisted_agrees(&state, key, Some(&view), &w));
}

#[test]
fn fast_slot_misses_when_the_host_slot_holds_another_record() {
    let key = sampler_key(0x7AB0_0011);
    let view = live_view(key);
    for made in [0, OTHER] {
        let w = World { made, keeps: true, ..World::default() };
        let state = state_for(key, Some(&view), Memo::Noted, DIRECT, &w);
        assert_eq!(fast(&state, key, DIRECT, &w), None);
        assert_ne!(slow_listed(key, Some(&view), DIRECT, &w).effects & MIRROR, 0);
    }
}

#[test]
fn fast_slot_misses_once_the_resource_is_released() {
    const FAKE: usize = 0xD7A0_0000_1000;
    let key = srv_key(FAKE, None);
    assert!(crate::descriptor::key_alive(key));
    let mut state = State::default();
    let facts = ViewFacts {
        flags: SLOT_RESOURCE_VIEW,
        structure: false,
        constant: false,
        trivial_refresh: false,
        addr_start: 0,
        addr_end: 0,
    };
    state.view_facts.insert(key, facts);
    state.seen_refresh_rw.insert(key);
    let w = World { made: key, ..World::default() };
    assert!(fast(&state, key, DIRECT, &w).is_some());
    crate::descriptor::forget(FAKE);
    assert!(!crate::descriptor::key_alive(key));
    assert_eq!(fast(&state, key, DIRECT, &w), None);
    let slow = slow_listed(key, None, DIRECT, &w);
    assert_eq!(slow.slot, TITLE_NULL);
}

#[test]
fn structure_views_stay_on_the_slow_path() {
    let key = srv_key(0, Some(structure_desc()));
    let view = live_view(key);
    assert!(crate::descriptor::structure_address(&view).is_some());
    let mut state = State::default();
    state.note_view_facts(key, &view);
    assert!(state.view_facts.is_empty());
    for (dst_slot, overflow) in [(DIRECT, None), (OVERFLOW, Some(700))] {
        let w = World { made: key, overflow, dynamic: Some(900), reusable: true, ..World::default() };
        let state = state_for(key, Some(&view), Memo::Forced, dst_slot, &w);
        assert!(state.view_facts[&key].structure);
        assert_eq!(fast(&state, key, dst_slot, &w), None);
    }
    let w = World { made: key, overflow: Some(700), dynamic: Some(900), reusable: true, ..World::default() };
    let overflow = slow_listed(key, Some(&view), OVERFLOW, &w);
    assert_eq!((overflow.effects, overflow.slot, overflow.cs), (DYN, 900, None));
    let direct = slow_listed(key, Some(&view), DIRECT, &w);
    assert_eq!((direct.effects, direct.slot, direct.cs), (0, DIRECT, None));
    let unlisted = slow_unlisted(key, Some(&view), DIRECT, &w);
    assert_eq!((unlisted.effects, unlisted.cs, unlisted.verifiable), (0, None, false));
}

#[test]
fn fast_slot_honours_the_refresh_marks_of_stores() {
    const FAKE: usize = 0xD7A0_0000_2000;
    let key = srv_key(FAKE, None);
    let facts = ViewFacts {
        flags: SLOT_RESOURCE_VIEW,
        structure: false,
        constant: false,
        trivial_refresh: false,
        addr_start: 0,
        addr_end: 0,
    };
    let mut state = State::default();
    state.view_facts.insert(key, facts);
    state.seen_refresh_ro.insert(key);
    let reading = World { made: key, seen_ro: true, ..World::default() };
    let storing = World { stores: true, ..reading };
    assert_eq!(fast(&state, key, DIRECT, &storing), None);
    assert!(fast(&state, key, DIRECT, &reading).is_some());
    state.seen_refresh_rw.insert(key);
    assert!(fast(&state, key, DIRECT, &storing).is_some());
    crate::descriptor::forget(FAKE);
}

#[test]
fn overflow_hit_has_no_host_check() {
    let key = sampler_key(0x7AB0_0012);
    let view = live_view(key);
    let w = World { overflow: Some(777), ..World::default() };
    let state = state_for(key, Some(&view), Memo::Noted, OVERFLOW, &w);
    let expected = CachedSlot { dst_slot: OVERFLOW, record_key: key, made_key: 0, addr_start: 0, addr_end: 0, flags: 0 };
    assert_eq!(fast(&state, key, OVERFLOW, &w), Some((777, expected)));
    assert!(assert_listed_agrees(&state, key, Some(&view), OVERFLOW, &w));
    assert_eq!(state.fast_slot(key, OVERFLOW, HOST_COUNT, || 0, || false, HEAP + 1, false), None);
    assert_eq!(state.fast_slot(key, OVERFLOW + 1, HOST_COUNT, || 0, || false, HEAP, false), None);
}

#[test]
fn constant_keys_stay_on_the_slow_path() {
    let key = cbv_key(0x00C0_3000, 256);
    assert_eq!(key >> 62, 1);
    let view = live_view(key);
    let mut state = State::default();
    state.note_view_facts(key, &view);
    assert!(state.view_facts.is_empty());
    state.view_facts.insert(key, view_facts(&View::Sampler([1; 13])));
    let w = World { made: key, keeps: true, ..World::default() };
    assert_eq!(fast(&state, key, DIRECT, &w), None);
    assert_ne!(slow_listed(key, Some(&view), DIRECT, &w).effects & CBV, 0);
}

#[test]
fn trivial_refresh_hits_with_no_refresh_marks() {
    let key = sampler_key(0x7AB0_0013);
    let view = live_view(key);
    let w = World { made: key, ..World::default() };
    let state = state_for(key, Some(&view), Memo::Noted, DIRECT, &w);
    assert!(state.seen_refresh_rw.is_empty() && state.seen_refresh_ro.is_empty());
    assert!(state.view_facts[&key].trivial_refresh);
    assert!(assert_listed_agrees(&state, key, Some(&view), DIRECT, &w));
    assert!(assert_unlisted_agrees(&state, key, Some(&view), &w));
}

#[test]
fn table_entry_constant_view_stays_on_the_slow_path() {
    let key = cbv_key(0, 0x4010);
    assert_eq!(key >> 62, 0);
    let view = live_view(key);
    assert_eq!(view, View::Constant(0, 0x4010));
    let mut state = State::default();
    state.note_view_facts(key, &view);
    assert!(state.view_facts.is_empty());
    let w = World { made: key, keeps: true, ..World::default() };
    let state = state_for(key, Some(&view), Memo::Forced, DIRECT, &w);
    assert_eq!(fast(&state, key, DIRECT, &w), None);
    let slow = slow_listed(key, Some(&view), DIRECT, &w);
    let null = CachedSlot { dst_slot: DIRECT, record_key: key, made_key: 0, addr_start: 0, addr_end: 0, flags: 0 };
    assert_eq!(slow, Slow { effects: 0, slot: TITLE_NULL, cs: Some(null), verifiable: true });
    let memoized = cached_slot_from(&view_facts(&view), DIRECT, key, key, true, true);
    assert_ne!(slow.cs, Some(memoized));
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn coin(&mut self) -> bool {
        self.next() & 1 != 0
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }
}

#[test]
fn fast_slot_agrees_with_the_slow_oracle_on_random_scenarios() {
    let alive: Vec<u64> = (0..4).map(|n| sampler_key(0x7AB0_0100 + n)).collect();
    let dead: Vec<u64> = (0..2)
        .map(|n| {
            let fake = 0xD7A0_0000_3000 + n * 0x100;
            let key = srv_key(fake, None);
            crate::descriptor::forget(fake);
            key
        })
        .collect();
    let constant = cbv_key(0x00C0_4000, 256);
    assert!(alive.iter().all(|&k| crate::descriptor::key_alive(k)));
    assert!(dead.iter().all(|&k| !crate::descriptor::key_alive(k)));
    let pool = views();
    let constants: Vec<View> = pool.iter().filter(|v| matches!(v, View::Constant(..))).cloned().collect();
    let mut rng = Rng(0x7AB1_E5EE_D000_0001);
    let (mut listed_hits, mut unlisted_hits) = (0, 0);
    for _ in 0..10_000 {
        let (key, view) = match rng.below(10) {
            0..=5 => (rng.pick(&alive), Some(pool[rng.below(pool.len())].clone())),
            6 | 7 => (rng.pick(&dead), None),
            8 => (constant, Some(constants[rng.below(constants.len())].clone())),
            _ => (0, None),
        };
        let remembered = if view.is_some() { view.clone() } else { Some(pool[rng.below(pool.len())].clone()) };
        let memo = rng.pick(&[Memo::Empty, Memo::Noted, Memo::Noted, Memo::Forced]);
        let dst_slot = if rng.coin() { DIRECT } else { OVERFLOW };
        let w = World {
            made: rng.pick(&[key, key, 0, OTHER]),
            keeps: rng.coin(),
            remade: rng.pick(&[(key, true), (key, false), (0, false), (0, true), (OTHER, false)]),
            mirror_ok: rng.coin(),
            failed: rng.below(4) == 0,
            seen_rw: rng.below(3) == 0,
            seen_ro: rng.below(3) == 0,
            stores: rng.coin(),
            refreshed_ok: rng.coin(),
            overflow: rng.coin().then(|| 700 + rng.below(8) as u32),
            dynamic: (rng.below(4) != 0).then_some(900),
            reusable: rng.coin(),
        };
        let state = state_for(key, remembered.as_ref(), memo, dst_slot, &w);
        let v = remembered.as_ref().expect("a remembered view");
        let eligible = memo != Memo::Empty && !matches!(v, View::Constant(..)) && crate::descriptor::structure_address(v).is_none();
        let marked = trivial_refresh(v) || w.seen_rw || (!w.stores && w.seen_ro);
        let placed = if dst_slot < HOST_COUNT { w.made == key } else { w.overflow.is_some() };
        let expect = key != 0 && key >> 62 != 1 && view.is_some() && eligible && marked && placed;
        let hit = assert_listed_agrees(&state, key, view.as_ref(), dst_slot, &w);
        assert_eq!(hit, expect, "key {key:#x} {view:?} {w:?}");
        listed_hits += usize::from(hit);
        if dst_slot < HOST_COUNT {
            let hit = assert_unlisted_agrees(&state, key, view.as_ref(), &w);
            assert_eq!(hit, expect, "key {key:#x} {view:?} {w:?}");
            unlisted_hits += usize::from(hit);
        }
    }
    assert!(listed_hits > 500, "{listed_hits}");
    assert!(unlisted_hits > 250, "{unlisted_hits}");
}

#[test]
fn list_change_clears_view_facts() {
    let key = sampler_key(0x7AB0_0014);
    let view = live_view(key);
    let mut state = State::default();
    state.enter_list(7, 1);
    state.note_view_facts(key, &view);
    state.enter_list(7, 2);
    assert!(state.view_facts.contains_key(&key));
    state.enter_list(8, 2);
    assert!(state.view_facts.is_empty());
    state.note_view_facts(key, &view);
    state.tables_done();
    state.enter_list(8, 2);
    assert!(state.view_facts.is_empty());
}

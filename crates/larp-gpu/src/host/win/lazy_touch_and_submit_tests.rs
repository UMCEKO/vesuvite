use super::*;
use std::sync::atomic::AtomicUsize;

fn linear_push_declared(out: &mut Vec<(usize, Vec<(usize, usize)>)>, key: usize, range: (usize, usize)) {
    match out.iter_mut().find(|(k, _)| *k == key) {
        Some((_, ranges)) => {
            if !ranges.contains(&range) {
                ranges.push(range);
            }
        }
        None => out.push((key, vec![range])),
    }
}

#[test]
fn declared_writes_dedup_matches_linear_reference() {
    let fixed = [
        (0x100usize, (0usize, 64usize)),
        (0x200, (128, 256)),
        (0x100, (0, 64)),
        (0x100, (0, 128)),
        (0x300, (64, 96)),
        (0x200, (128, 256)),
        (0x200, (512, 640)),
        (0x100, (256, 512)),
    ];
    let mut fast: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    let mut by_key: FastMap<usize, usize> = FastMap::default();
    let mut linear: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    for &(key, range) in &fixed {
        push_declared_range(&mut fast, &mut by_key, key, || key, range);
        linear_push_declared(&mut linear, key, range);
    }
    assert_eq!(fast, linear);

    // Deterministic fuzz over interleaved keys and partially repeated ranges.
    let mut seed: u64 = 0x5EED_CAFE_BABE_1234;
    let mut next = || -> usize {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize
    };
    let mut fast_fuzz: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    let mut by_key_fuzz: FastMap<usize, usize> = FastMap::default();
    let mut linear_fuzz: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    for _ in 0..300 {
        let key = 0x1000 + (next() % 17) * 8;
        let addr = (next() % 12) * 64;
        let len = ((next() % 4) + 1) * 64;
        let range = (addr, addr + len);
        push_declared_range(&mut fast_fuzz, &mut by_key_fuzz, key, || key, range);
        linear_push_declared(&mut linear_fuzz, key, range);
    }
    assert_eq!(fast_fuzz, linear_fuzz);
}

#[test]
fn flight_touch_pending_materializes_lazily_and_caches() {
    let touch = FlightTouch::Pending {
        noted: PreludeNotes { moves: vec![11, 22], read: vec![33, 44] },
        from: 42,
        built: std::sync::OnceLock::new(),
    };
    match &touch {
        FlightTouch::Pending { built, .. } => assert!(built.get().is_none()),
        FlightTouch::Ready(_) => panic!("expected Pending"),
    }
    let calls = AtomicUsize::new(0);
    let first = touch.get_or_build(|noted, from| {
        calls.fetch_add(1, Ordering::Relaxed);
        Touch::of(&[], None, noted, from)
    });
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(first.from, 42);
    assert!(first.textures.get(&11).is_some_and(|u| u.bracket && !u.write));
    assert!(first.textures.get(&22).is_some_and(|u| u.bracket && !u.write));
    assert!(first.fills.contains(&33));
    assert!(first.fills.contains(&44));

    let second = touch.get_or_build(|_, _| panic!("builder must not run twice"));
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert!(std::ptr::eq(first, second));
}

#[test]
fn flight_touch_ready_returns_without_invoking_builder() {
    let touch = FlightTouch::Ready(Box::new(Touch { from: 99, ..Touch::default() }));
    let got = touch.get_or_build(|_, _| panic!("Ready touch must not invoke builder"));
    assert_eq!(got.from, 99);
}

#[test]
fn clone_step_shadow_returns_none_for_out_of_bounds() {
    assert!(clone_step_shadow(&[], 0, 0).is_none());
}

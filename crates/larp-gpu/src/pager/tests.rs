use super::*;
use std::time::{Duration, Instant};

#[test]
fn auto_stream_budget_only_lowers_small_cards_without_an_asked_budget() {
    const MIB: u64 = 1 << 20;
    // An asked-for budget always stands, whatever the card.
    assert_eq!(auto_stream_budget(2000 * MIB, 8 << 30, 8 << 30), 2000 * MIB);
    assert_eq!(auto_stream_budget(2000 * MIB, 16 << 30, 16 << 30), 2000 * MIB);
    // No ask: a third of the smaller of process budget and the adapter's
    // physical memory, gated on the physical size being under 10 GiB.
    assert_eq!(auto_stream_budget(0, 8 << 30, 8 << 30), ((8 << 30) / 3) & !0xFFFF);
    assert_eq!(auto_stream_budget(0, 6 << 30, 8 << 30), 2 << 30);
    // A larger adapter whose process budget currently sits below the
    // gate (pressure, or a low --card-budget) is not a small card.
    assert_eq!(auto_stream_budget(0, 8 << 30, 16 << 30), 0);
    assert_eq!(auto_stream_budget(0, 4 << 30, 16 << 30), 0);
    // At and above the physical gate, and with either figure unknown,
    // nothing is asked for.
    assert_eq!(auto_stream_budget(0, 10 << 30, 10 << 30), 0);
    assert_eq!(auto_stream_budget(0, 16 << 30, 16 << 30), 0);
    assert_eq!(auto_stream_budget(0, 0, 0), 0);
    assert_eq!(auto_stream_budget(0, 8 << 30, 0), 0);
}

fn refused(budget: u64, budget_bytes: u64, room: u64, room_bytes: u64) -> Refused {
    Refused { budget, budget_bytes, room, room_bytes }
}

#[test]
fn settling_resting_entries_reuses_capacity_while_reads_remain_in_flight() {
    let mut resting = Vec::with_capacity(8);
    resting.extend([(1u32, 0usize, 1u32), (2, 0, 1), (3, 0, 1), (4, 0, 1)]);
    let capacity = resting.capacity();
    let mut released = [0u32; 2];
    let mut released_count = 0;

    settle_resting(
        &mut resting,
        |page, _| page % 2 == 0,
        |page, _, _| {
            released[released_count] = page;
            released_count += 1;
        },
    );

    released.sort_unstable();
    assert_eq!(released, [1, 3]);
    assert_eq!(resting.len(), 2);
    assert!(resting.iter().all(|(page, _, _)| page % 2 == 0));
    assert_eq!(resting.capacity(), capacity);

    for _ in 0..32 {
        settle_resting(
            &mut resting,
            |_, _| true,
            |_, _, _| panic!("in-flight entries must remain"),
        );
        assert_eq!(resting.capacity(), capacity);
    }
}

#[test]
fn refusals_quiet_until_a_hand_out_is_refused() {
    let mut r = Refusals::new();
    let t0 = Instant::now();
    assert_eq!(r.note(t0, Refused::default()), None);
    assert_eq!(r.note(t0 + Duration::from_secs(600), Refused::default()), None);
}

#[test]
fn first_refusal_said_at_once_then_at_most_once_a_period() {
    let mut r = Refusals::new();
    let t0 = Instant::now();
    assert_eq!(
        r.note(t0, refused(3, 3 << 20, 1, 64 << 10)),
        Some((refused(3, 3 << 20, 1, 64 << 10), None))
    );
    // Within the period: counted and summed, not said.
    assert_eq!(
        r.note(t0 + Duration::from_secs(1), refused(5, 5 << 20, 0, 0)),
        None
    );
    assert_eq!(
        r.note(
            t0 + REFUSALS_EVERY - Duration::from_millis(1),
            refused(2, 8 << 10, 4, 4 << 20)
        ),
        None
    );
    // At the period: the sums since the last line, per reason, and the time since it.
    assert_eq!(
        r.note(t0 + REFUSALS_EVERY, Refused::default()),
        Some((refused(7, (5 << 20) + (8 << 10), 4, 4 << 20), Some(REFUSALS_EVERY)))
    );
    // Counts and bytes start again from zero.
    assert_eq!(r.note(t0 + 3 * REFUSALS_EVERY, Refused::default()), None);
    assert_eq!(
        r.note(t0 + 3 * REFUSALS_EVERY, refused(0, 0, 2, 128 << 10)),
        Some((refused(0, 0, 2, 128 << 10), Some(2 * REFUSALS_EVERY)))
    );
}

#[test]
fn refusals_line_says_the_bytes_refused_per_reason() {
    let line = refusals_line(
        refused(12, 48 << 20, 3, 1_258_291),
        Some(REFUSALS_EVERY),
        1998 << 20,
        2000 << 20,
        budget_from(BUDGET_AUTO),
    );
    assert_eq!(
        line,
        "streamed memory: 12 refusals of 48.0 MB in all for the title's budget and 3 of 1.2 MB \
             for room in the arena in the last 60 s (in use 1998.0 MB of a 2000.0 MB budget, \
             automatic for this card's memory); while refused, the title may show lower-detail or \
             missing streamed models and textures"
    );
    let first = refusals_line(
        refused(1, 64 << 10, 0, 0),
        None,
        0,
        0,
        budget_from(BUDGET_TITLES),
    );
    assert!(first.contains(
        "1 refusal of 0.1 MB in all for the title's budget and 0 of 0.0 MB for room in the \
             arena since the start (in use 0.0 MB of a 0.0 MB budget, the title's own)"
    ));
    assert_eq!(budget_from(BUDGET_ASKED), "asked for at launch");
}

#[test]
fn the_lock_is_taken_only_with_refusals_new_or_held() {
    assert!(!must_note(Refused::default(), false));
    assert!(must_note(Refused::default(), true));
    assert!(must_note(refused(0, 0, 1, 0), false));
    // Bytes swapped in the report after their count still go in.
    assert!(must_note(refused(0, 64 << 10, 0, 0), false));
    let mut r = Refusals::new();
    let t0 = Instant::now();
    assert!(!r.held());
    assert!(r.note(t0, refused(1, 1, 0, 0)).is_some());
    assert!(!r.held());
    assert_eq!(r.note(t0, refused(0, 0, 1, 1)), None);
    assert!(r.held());
    assert!(r.note(t0 + REFUSALS_EVERY, Refused::default()).is_some());
    assert!(!r.held());
}

#[test]
fn refusal_sums_saturate() {
    let mut r = Refusals::new();
    let t0 = Instant::now();
    assert!(r.note(t0, refused(1, 1, 0, 0)).is_some());
    assert_eq!(r.note(t0, refused(1, u64::MAX, 0, 0)), None);
    assert_eq!(
        r.note(t0 + REFUSALS_EVERY, Refused::default()),
        Some((refused(1, u64::MAX, 0, 0), Some(REFUSALS_EVERY)))
    );
}

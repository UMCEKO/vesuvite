#[allow(unused_imports)]
use super::*;

#[cfg(test)]
pub(super) mod window_reach_tests {
    use super::window_reach;
    use crate::regions::{take, touches_taken, untake};

    /// Whether an ask through a window would be said as reading a taken
    /// buffer, as `loose` decides it.
    fn reaches_taken(address: u64, end: u64, window_end: u64, unsized_ask: bool) -> bool {
        let (at, bytes) = window_reach(address, end, window_end, unsized_ask);
        touches_taken(at as usize, bytes as usize)
    }

    #[test]
    fn a_sized_ask_reads_its_own_range() {
        assert_eq!(window_reach(0x1000, 0x1800, 0x40_0000, false), (0x1000, 0x800));
    }

    #[test]
    fn an_unsized_ask_reads_to_the_window_end() {
        assert_eq!(window_reach(0x1000, 0x1001, 0x40_0000, true), (0x1000, 0x40_0000 - 0x1000));
    }

    #[test]
    fn an_empty_ask_still_reads_a_byte() {
        assert_eq!(window_reach(0x1000, 0x1000, 0x40_0000, false), (0x1000, 1));
    }

    /// The first case a play run said as an error: a 2 KiB view through a
    /// 4 MiB window that holds a taken buffer 6.9 KB below it. Placed far
    /// from other tests' addresses.
    #[test]
    fn a_view_beside_a_taken_buffer_does_not_reach_it() {
        const BASE: u64 = 0x7e00_0000_0000;
        let (window, window_end) = (BASE + 0x15cc0_0000, BASE + 0x15cc0_0000 + 0x40_0000);
        let taken = BASE + 0x15cc2_b980;
        assert!(take(taken as usize, 0x158));
        // The window as a whole meets the taken buffer.
        assert!(touches_taken(window as usize, (window_end - window) as usize));
        // The view does not: it reads 0x15cc2d5d0+2048.
        let view = BASE + 0x15cc2_d5d0;
        assert!(!reaches_taken(view, view + 2048, window_end, false));
        // A view over the taken buffer's end does.
        assert!(reaches_taken(taken + 0x100, taken + 0x200, window_end, false));
        // An unsized ask below the buffer reads on into it; one above does not.
        assert!(reaches_taken(taken - 0x40, taken - 0x3f, window_end, true));
        assert!(!reaches_taken(view, view + 1, window_end, true));
        assert!(untake(taken as usize));
    }

    /// A sized ask through a window made before a buffer in it was taken,
    /// starting below the buffer and running into it, reaches it: a
    /// reused window checks it as a new one does.
    #[test]
    fn a_sized_ask_into_a_buffer_taken_later_reaches_it() {
        const BASE: u64 = 0x7e00_0100_0000;
        let window_end = BASE + 0x40_0000;
        let ask = BASE + 0x1000;
        assert!(!reaches_taken(ask, ask + 0x200, window_end, false));
        let taken = ask + 0x100;
        assert!(take(taken as usize, 0x100));
        assert!(reaches_taken(ask, ask + 0x200, window_end, false));
        // One that ends below the buffer does not.
        assert!(!reaches_taken(ask, ask + 0x100, window_end, false));
        assert!(untake(taken as usize));
    }
}

#[cfg(test)]
pub(super) mod grid_start_tests {
    use super::{LEAD, grid_start};

    const LINE: u64 = 1 << 16;

    /// The view's first byte lies a whole number of elements into the
    /// buffer from `from`, and inside the copy.
    fn on_grid(offset: u64, element: u64, from: u64) -> bool {
        let at = LEAD + offset;
        from != LEAD && from % LINE == 0 && from <= at && (at - from) % element == 0
    }

    /// The two views two play runs left null: 12-byte elements in the
    /// copy's first line, 8 and 4 bytes past an element.
    #[test]
    fn first_line_views_get_a_buffer_from_below_the_copy() {
        for offset in [30_032, 8_656] {
            let from = grid_start(offset, 12, LEAD).expect("a line below the copy");
            assert!(from < LEAD, "offset {offset}: from {from:#x}");
            assert!(on_grid(offset, 12, from), "offset {offset}");
        }
    }

    /// Without the lines below, as before, they had none.
    #[test]
    fn without_a_lead_first_line_views_have_none() {
        assert_eq!(grid_start(30_032, 12, 0), None);
        assert_eq!(grid_start(8_656, 12, 0), None);
    }

    /// Views past the first lines keep the buffer above the copy's start
    /// they had before (one line up for 4 past an element, two for 8).
    #[test]
    fn later_views_keep_their_line_above() {
        let four_past = 3 * LINE + 4 * 12 + 4 - (3 * LINE) % 12;
        let from = grid_start(four_past, 12, LEAD).unwrap();
        assert!(from > LEAD && on_grid(four_past, 12, from));
        assert_eq!(grid_start(four_past, 12, 0).map(|f| f + LEAD), Some(from));
    }

    /// Every dword of the copy's first lines is reached for 12-byte elements.
    #[test]
    fn every_dword_in_the_first_lines_is_reached() {
        for offset in (0..2 * LINE).step_by(4) {
            if offset % 12 == 0 {
                continue;
            }
            let from = grid_start(offset, 12, LEAD).unwrap_or_else(|| panic!("offset {offset}"));
            assert!(on_grid(offset, 12, from), "offset {offset}");
        }
    }

    #[test]
    fn no_element_no_grid() {
        assert_eq!(grid_start(100, 0, LEAD), None);
    }
}

#[cfg(all(test, target_os = "linux"))]
pub(super) mod linux_overlap_tests {
    use super::{CARD_BYTES, Card, Shadow, card_dirty, has_card_dirty, record_read_race};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};

    #[test]
    fn read_race_counts_only_in_flight_nonzero_copies() {
        let _ = Shadow::race_stats();
        assert!(!record_read_race(0, 0, 256));
        assert!(!record_read_race(4, 4, 256));
        assert!(!record_read_race(3, 5, 256));
        assert!(!record_read_race(6, 5, 0));
        assert!(record_read_race(6, 5, 128));
        assert!(record_read_race(9, 5, 64));
        assert_eq!(Shadow::race_stats(), (2, 192));
        assert_eq!(Shadow::race_stats(), (0, 0));
    }

    #[test]
    fn dirty_card_queue_returns_only_dirty_shadows() {
        let make_carded = |id: u32, start: u64| {
            let mut s = Shadow::new(
                larp_gpu_abi::BufferId::from_parts(id, 1),
                std::ptr::null_mut(),
                0,
                start,
                0x20000,
            );
            CARD_BYTES[0].fetch_add(0x20000, Ordering::Relaxed);
            s.card = Some(Card {
                staging: larp_gpu_abi::BufferId::from_parts(id + 100, 1),
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                size: 0x20000,
                dirty_queued: AtomicBool::new(false),
                self_weak: OnceLock::new(),
            });
            let arc = Arc::new(s);
            let _ = arc.card.as_ref().unwrap().self_weak.set(Arc::downgrade(&arc));
            arc
        };
        let _ = card_dirty(1);
        let clean = make_carded(1, 0x1000_0000);
        let dirty = make_carded(2, 0x2000_0000);
        assert!(!has_card_dirty());
        assert!(card_dirty(2).is_empty());

        dirty.card_changed(0x100, 0x300);
        dirty.card_changed(0x300, 0x500);
        assert!(has_card_dirty());
        let taken = card_dirty(3);
        assert_eq!(taken.len(), 1);
        assert!(Arc::ptr_eq(&taken[0].0, &dirty));
        assert_eq!(taken[0].1, vec![(0x100, 0x500)]);
        assert!(!Arc::ptr_eq(&taken[0].0, &clean));
        assert!(!has_card_dirty());
        assert!(card_dirty(4).is_empty());
        assert!(!dirty.card.as_ref().unwrap().dirty_queued.load(Ordering::Acquire));
    }
}

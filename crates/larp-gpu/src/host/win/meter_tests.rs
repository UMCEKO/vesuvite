use std::sync::Arc;
use std::time::Duration;

use tracing::span::{Attributes, Id, Record};

use super::*;

/// Keeps the text of every line logged at the level or above (info:
/// what a release build shows).
struct Lines(Arc<Mutex<Vec<String>>>, tracing::Level);

impl tracing::Subscriber for Lines {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        *metadata.level() <= self.1
    }

    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _: &Id, _: &Record<'_>) {}

    fn record_follows_from(&self, _: &Id, _: &Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        struct Text(String);
        impl tracing::field::Visit for Text {
            fn record_debug(
                &mut self,
                field: &tracing::field::Field,
                value: &dyn std::fmt::Debug,
            ) {
                if field.name() == "message" {
                    self.0 = format!("{value:?}");
                }
            }
        }
        let mut text = Text(String::new());
        event.record(&mut text);
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(text.0);
    }

    fn enter(&self, _: &Id) {}

    fn exit(&self, _: &Id) {}
}

/// A message-only window of the system's STATIC class: the meter reads
/// and sets its caption as it does the title's window, with no display.
fn window() -> HWND {
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, HWND_MESSAGE, WINDOW_EX_STYLE, WINDOW_STYLE,
    };
    // SAFETY: a predefined class and NUL-terminated names; the
    // message-only parent, no menu or creation data.
    unsafe {
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            windows::core::w!("STATIC"),
            windows::core::w!("larp meter test"),
            WINDOW_STYLE(0),
            0,
            0,
            1,
            1,
            Some(HWND_MESSAGE),
            None,
            None,
            None,
        )
    }
    .expect("a message-only window")
}

/// Presents `frames` frames to `hwnd` as one second's: the last of them
/// finds a second gone by, and `since_logged` since the last logged line.
fn second(meter: &mut Meter, hwnd: HWND, frames: u32, since_logged: Duration) {
    for _ in 1..frames {
        meter.frame(hwnd);
    }
    let now = std::time::Instant::now();
    meter.since = now
        .checked_sub(Duration::from_secs(1))
        .expect("a clock past its first second");
    meter.logged = now
        .checked_sub(since_logged)
        .expect("a clock past the time between logged lines");
    meter.frame(hwnd);
}

/// The first line that starts with `prefix`.
fn line(lines: &[String], prefix: &str) -> String {
    lines
        .iter()
        .find(|l| l.starts_with(prefix))
        .cloned()
        .unwrap_or_else(|| panic!("no line {prefix:?} in {lines:#?}"))
}

/// Held by a test for as long as it drives a Meter or changes what one
/// reads: a Meter takes process-wide counters, so two driven at once
/// under the parallel runner take each other's counts. No test outside
/// this module may drive one or bump the counters these tests read.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// The card's clock's thread of each host queue as watching it or not,
/// until dropped.
struct Watched([bool; 2]);

impl Watched {
    fn new(queues: [bool; 2]) -> Self {
        Watched([0, 1].map(|q| CARD_CLOCK_WATCHED[q].swap(queues[q], Ordering::Relaxed)))
    }
}

impl Drop for Watched {
    fn drop(&mut self) {
        for (q, was) in self.0.into_iter().enumerate() {
            CARD_CLOCK_WATCHED[q].store(was, Ordering::Relaxed);
        }
    }
}

#[test]
fn the_frame_line_says_how_busy_the_card_was() {
    let _serial = serial();
    let lines = Arc::new(Mutex::new(Vec::new()));
    tracing::subscriber::with_default(Lines(lines.clone(), tracing::Level::INFO), || {
        let hwnd = window();
        let mut meter = Meter::new();
        // Nothing of ours queued for 250 ms of each second's 10
        // frames, as far as the clock's threads counted: none watches
        // (no send in this test, so no card's clock), then one of the
        // two, then both.
        for queues in [[false, false], [true, false], [false, true], [true, true]] {
            let _watched = Watched::new(queues);
            CARD_CLOCK_US[0].fetch_add(250_000, Ordering::Relaxed);
            second(&mut meter, hwnd, 10, Duration::from_secs(5));
        }
    });
    let lines = lines.lock().unwrap();
    let frames: Vec<&String> = lines
        .iter()
        .filter(|l| l.starts_with("10.0 fps, "))
        .collect();
    let [unknown @ .., counted] = &frames[..] else {
        panic!("no frame lines in {lines:#?}")
    };
    assert_eq!(unknown.len(), 3, "{lines:#?}");
    // What the line said before stays as it was, for its readers.
    for frame in &frames {
        assert!(
            frame.contains(" draws/frame; dropped per frame: "),
            "{frame}"
        );
    }
    let tail = " indirect executions; the card's busy share unknown (no card clock)";
    for frame in unknown {
        assert!(frame.ends_with(tail), "{lines:#?}");
    }
    let tail = " indirect executions; the card about 75% busy";
    assert!(counted.ends_with(tail), "{counted}");
}

#[test]
fn the_busy_share_is_said_unknown_without_the_cards_clock() {
    assert_eq!(busy_text(Some(96.6)), "the card about 97% busy");
    assert_eq!(
        busy_text(None),
        "the card's busy share unknown (no card clock)"
    );
}

/// The lines logged from the frame line on.
fn from_the_frame_line(lines: &[String]) -> &[String] {
    let at = lines.iter().position(|l| l.starts_with("10.0 fps, "));
    &lines[at.unwrap_or_else(|| panic!("no frame line in {lines:#?}"))..]
}

#[test]
fn reflex_sleeps_follow_the_frame_line_at_info_while_there_are_any() {
    let _serial = serial();
    let lines = Arc::new(Mutex::new(Vec::new()));
    let reports =
        tracing::subscriber::with_default(Lines(lines.clone(), tracing::Level::INFO), || {
            let hwnd = window();
            let mut meter = Meter::new();
            let _on = crate::reflex::testing::On::new();
            // Three sleeps before the first report, one before the second
            // (counted since the first only), none before the third.
            [&[2_000, 4_000, 9_000][..], &[1_000], &[]].map(|sleeps| {
                for &us in sleeps {
                    crate::reflex::testing::slept(us);
                }
                second(&mut meter, hwnd, 10, Duration::from_secs(5));
                std::mem::take(&mut *lines.lock().unwrap())
            })
        });
    // Only the card's memory, where a device reports it, comes between.
    let after = |report: &[String]| -> Option<String> {
        let mut after = from_the_frame_line(report)[1..].iter();
        after.find(|l| !l.starts_with("  card memory, ")).cloned()
    };
    let said = "  Reflex: 3 sleeps before a game tick since the last line, 5.0 ms on average, the longest 9.0 ms";
    assert_eq!(after(&reports[0]).as_deref(), Some(said), "{reports:#?}");
    let said = "  Reflex: 1 sleeps before a game tick since the last line, 1.0 ms on average, the longest 1.0 ms";
    assert_eq!(after(&reports[1]).as_deref(), Some(said), "{reports:#?}");
    from_the_frame_line(&reports[2]);
    assert!(
        !reports[2].iter().any(|l| l.contains("Reflex")),
        "{reports:#?}"
    );
}

#[test]
fn reflex_sleeps_are_not_said_while_reflex_is_off_nor_later() {
    let _serial = serial();
    let lines = Arc::new(Mutex::new(Vec::new()));
    tracing::subscriber::with_default(Lines(lines.clone(), tracing::Level::DEBUG), || {
        let hwnd = window();
        let mut meter = Meter::new();
        {
            // On with no game tick: counted for the diagnostics' line only.
            let _on = crate::reflex::testing::On::new();
            second(&mut meter, hwnd, 10, Duration::from_secs(5));
        }
        let on = std::mem::take(&mut *lines.lock().unwrap());
        let counted = line(&on, "Reflex since the last line: ");
        let none = "0 sleeps before a game tick, 0.0 ms on average, the longest 0.0 ms;";
        assert!(counted.contains(none), "{counted}");
        assert!(!on.iter().any(|l| l.starts_with("  Reflex")), "{on:#?}");
        // Off: sleeps counted all the same are not said,
        crate::reflex::testing::slept(3_000);
        second(&mut meter, hwnd, 10, Duration::from_secs(5));
        let off = std::mem::take(&mut *lines.lock().unwrap());
        from_the_frame_line(&off);
        assert!(!off.iter().any(|l| l.contains("Reflex")), "{off:#?}");
        // nor once it is on again: they are not of the time since
        // the last line.
        let _on = crate::reflex::testing::On::new();
        second(&mut meter, hwnd, 10, Duration::from_secs(5));
    });
    let lines = lines.lock().unwrap();
    let counted = line(&lines, "Reflex since the last line: ");
    assert!(
        counted.contains("0 sleeps before a game tick, 0.0 ms on average, the longest 0.0 ms;"),
        "{counted}"
    );
    assert!(
        !lines.iter().any(|l| l.starts_with("  Reflex")),
        "{lines:#?}"
    );
}

#[test]
fn the_card_memory_line_says_use_and_budget_in_megabytes() {
    let mb = |n: u64| n << 20;
    assert_eq!(
        card_memory_line([[mb(10_300), mb(9_012), 1, 2], [mb(15_000), mb(312), 3, 4]]),
        "  card memory, the system's count: the card's own in use 9012 MB of a budget of 10300 MB, the PC's \
             shared with the card in use 312 MB of 15000 MB"
    );
}

#[test]
#[ignore = "requires a D3D12 adapter"]
fn the_card_memory_line_follows_the_frame_line_at_info() {
    let _serial = serial();
    host().expect("a D3D12 device");
    let lines = Arc::new(Mutex::new(Vec::new()));
    tracing::subscriber::with_default(Lines(lines.clone(), tracing::Level::INFO), || {
        let mut meter = Meter::new();
        second(&mut meter, window(), 10, Duration::from_secs(5));
    });
    let lines = lines.lock().unwrap();
    let memory = &from_the_frame_line(&lines)[1];
    let start = "  card memory, the system's count: the card's own in use ";
    assert!(
        memory.starts_with(start) && memory.contains(" MB of a budget of "),
        "{lines:#?}"
    );
}

#[test]
fn counters_taken_by_logged_lines_are_per_frame_since_the_last_line() {
    let _serial = serial();
    let lines = Arc::new(Mutex::new(Vec::new()));
    tracing::subscriber::with_default(Lines(lines.clone(), tracing::Level::DEBUG), || {
        let hwnd = window();
        let mut meter = Meter::new();
        // 400 of each over the 40 frames of two seconds, the first
        // of which logs no line.
        for _ in 0..400 {
            crate::allocators::skipped();
            crate::made::at("probe", 0);
        }
        crate::shadow::SMALL[1].fetch_add(400, Ordering::Relaxed);
        crate::shadow::SMALL[2].fetch_add(800, Ordering::Relaxed);
        for (i, n) in [40, 80, 120, 160].into_iter().enumerate() {
            crate::shadow::MERGE_SETTLES[i].fetch_add(n, Ordering::Relaxed);
        }
        for (i, n) in [400, 800, 1200, 1600, 2000].into_iter().enumerate() {
            crate::draw::HEAP_PASS_WHY[i].fetch_add(n, Ordering::Relaxed);
        }
        for (i, n) in [400, 800].into_iter().enumerate() {
            crate::descriptor::host::FREED_SLOTS[i].fetch_add(n, Ordering::Relaxed);
        }
        second(&mut meter, hwnd, 30, Duration::ZERO);
        lines.lock().unwrap().clear();
        // Taken every second: 20 passes over the 10 frames of the last.
        CARD_PASSES[0].fetch_add(20, Ordering::Relaxed);
        second(&mut meter, hwnd, 10, Duration::from_secs(5));
        let first: Vec<String> = std::mem::take(&mut *lines.lock().unwrap());
        for (prefix, want) in [
            ("command allocators a frame:", "held nothing 10.0"),
            ("host objects made a frame: 10.0", "probe at host.rs"),
            (
                "small title buffers' copies",
                "per frame: 10 asked for in the card's memory, 20 in the PC's",
            ),
            (
                "small title buffers' copies",
                "not write-watched 1.00, the journal could not say 2.00, no snapshot 3.00",
            ),
            (
                "small title buffers' copies",
                "copies in the card's memory 4.00",
            ),
            (
                "buffer views picked by index, looked at",
                ": 10 written, 20 whose",
            ),
            (
                "buffer views picked by index, looked at",
                "30 whose memory's host copies changed, 40 in a pass",
            ),
            (
                "buffer views picked by index, looked at",
                "the title freed per frame: 10, 20 of them",
            ),
            (
                "our passes over copies in the card's memory per frame:",
                " 2 hash passes",
            ),
        ] {
            let l = line(&first, prefix);
            assert!(l.contains(want), "{want:?} not in {l}");
        }
        // The next line counts the frames since this one, not all.
        for _ in 0..50 {
            crate::allocators::skipped();
        }
        second(&mut meter, hwnd, 5, Duration::from_secs(5));
    });
    let lines = lines.lock().unwrap();
    let allocators = line(&lines, "command allocators a frame:");
    assert!(allocators.contains("held nothing 10.0"), "{allocators}");
}

use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::Way;

const N: usize = Way::Outside as usize + 1;
static TOTAL: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

struct Local {
    counts: [Cell<u64>; N],
    adds: Cell<u32>,
}

thread_local! {
    static LOCAL: Local = const { Local { counts: [const { Cell::new(0) }; N], adds: Cell::new(0) } };
}

/// A thread's counts go to the totals after this many.
pub(crate) const TOGETHER: u32 = 256;

pub(crate) fn add(way: Way) {
    if !(cfg!(feature = "diagnostics") || crate::cardzones::times()) {
        return;
    }
    LOCAL.with(|l| {
        let c = &l.counts[way as usize];
        c.set(c.get() + 1);
        l.adds.set(l.adds.get() + 1);
        if l.adds.get() == TOGETHER {
            l.adds.set(0);
            for (total, mine) in TOTAL.iter().zip(&l.counts) {
                match mine.replace(0) {
                    0 => {}
                    v => {
                        total.fetch_add(v, Relaxed);
                    }
                }
            }
        }
    });
}

/// The counts since the last call with `seen`, per frame, as text.
fn text(seen: &Mutex<[u64; N]>, frames: f64) -> String {
    let v: [f64; N] = {
        let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
        std::array::from_fn(|i| {
            let now = TOTAL[i].load(Relaxed);
            let n = now.wrapping_sub(seen[i]);
            seen[i] = now;
            n as f64 / frames.max(1.0)
        })
    };
    let at = |w: Way| v[w as usize];
    format!(
        "{:.0} of bytes of the fed heap, no view made (their records carry the bytes' place); made as views: {:.0} \
             typed, {:.0} unordered, {:.0} outside the fed heap",
        at(Way::Bytes),
        at(Way::Typed),
        at(Way::Unordered),
        at(Way::Outside),
    )
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    static SEEN: Mutex<[u64; N]> = Mutex::new([0; N]);
    tracing::debug!("  placed buffer views at the title's making per frame: {}", text(&SEEN, frames));
}

/// Behind the report of the card's time (`LARP_CARD_TIMES`): the
/// counts since the last report, `frames` being the frames of that time.
pub(crate) fn report(frames: f64) {
    static SEEN: Mutex<[u64; N]> = Mutex::new([0; N]);
    tracing::info!(
        "placed buffer views at the title's making (LARP_CARD_TIMES), per frame over {frames:.0} frames: {}",
        text(&SEEN, frames)
    );
}

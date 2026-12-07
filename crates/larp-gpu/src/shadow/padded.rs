use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::writers::DEPTH;

/// Views found by their buffer cut to its size, by the bytes cut
/// (1 to 15); left to the padded width: not the buffer rounded up to
/// 16 B, the view's elements past the buffer's end; cut with another
/// buffer registered in the bytes left out; windows outside buffers
/// made for asks in the two heaps.
const CUT: usize = 0;
const NOT_PADDED: usize = 16;
const READ_PAST: usize = 17;
const TAIL_HELD: usize = 18;
const WINDOWS: usize = 19;
const N: usize = 20;
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
/// The counts at the last report.
static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);

/// Per creation chain of the buffer cut to (none: a buffer of the
/// API's): views cut, distinct buffers, the most bytes cut.
#[derive(Default)]
struct Site {
    views: u64,
    buffers: u64,
    most: u64,
}
type Sites = HashMap<[u64; DEPTH], Site>;
static SITES: Mutex<Option<Sites>> = Mutex::new(None);
/// The buffers (start, bytes) cut to so far, at most [`BUFFERS_MOST`].
static CUT_TO: Mutex<Option<HashSet<(u64, u64)>>> = Mutex::new(None);
const BUFFERS_MOST: usize = 1 << 16;

pub(super) fn seen(
    base: u64,
    len: u64,
    width: u64,
    padded: bool,
    inside: bool,
    tail_held: bool,
    chain: Option<[u64; DEPTH]>,
) {
    let add = |i: usize| COUNTS[i].fetch_add(1, Relaxed);
    if !padded {
        add(NOT_PADDED);
        return;
    }
    if !inside {
        add(READ_PAST);
        return;
    }
    let cut = width - len;
    add(CUT + cut as usize);
    if tail_held {
        add(TAIL_HELD);
    }
    let new = {
        let mut set = CUT_TO.lock().unwrap_or_else(|e| e.into_inner());
        let set = set.get_or_insert_with(HashSet::new);
        set.len() < BUFFERS_MOST && set.insert((base, len))
    };
    let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let site = sites.get_or_insert_with(HashMap::new).entry(chain.unwrap_or([0; DEPTH])).or_default();
    site.views += 1;
    site.buffers += u64::from(new);
    site.most = site.most.max(cut);
}

/// A window outside buffers was made for an ask in the two heaps.
pub(super) fn window_made() {
    COUNTS[WINDOWS].fetch_add(1, Relaxed);
}

pub(super) fn report(frames: f64) {
    let now: [u64; N] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
    let last = std::mem::replace(&mut *LAST.lock().unwrap_or_else(|e| e.into_inner()), now);
    let per = |i: usize| (now[i] - last[i]) as f64 / frames.max(1.0);
    let cut_now: u64 = now[CUT..CUT + 16].iter().sum();
    let cut_last: u64 = last[CUT..CUT + 16].iter().sum();
    let by_bytes: Vec<String> =
        (1..16).filter(|&b| now[CUT + b] > 0).map(|b| format!("{b} B {}", now[CUT + b])).collect();
    let sites: Vec<String> = {
        let sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
        let mut rows: Vec<(&[u64; DEPTH], &Site)> = sites.iter().flatten().collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r.1.views));
        rows.iter()
            .take(12)
            .map(|(chain, s)| {
                let by = if chain.iter().all(|&f| f == 0) {
                    "a buffer of the API's".to_owned()
                } else {
                    crate::writers::chain_text(chain)
                };
                format!("{} views, {} buffers, up to {} B cut: {by}", s.views, s.buffers, s.most)
            })
            .collect()
    };
    let (alive, alive_bytes) = super::windows_in_heaps();
    tracing::debug!(
        "  buffer views whose description pads their buffer (the width rounded up to 16 B past it), per frame: \
             found by the buffer cut to its size {:.1} ({cut_now} since the start; by the bytes cut: {}); left to the \
             padded width: not the buffer's size rounded up to 16 B {:.1} ({} since the start), elements past the \
             buffer's end {:.1} ({} since the start); cut with another buffer registered in the bytes left out (must \
             be 0) {} since the start; by the creation of the buffer cut to, since the start: {}. Windows outside \
             buffers for asks in the two heaps: made {:.2} a frame ({} since the start), alive {alive} ({:.1} MB)",
        (cut_now - cut_last) as f64 / frames.max(1.0),
        if by_bytes.is_empty() { "none".to_owned() } else { by_bytes.join(", ") },
        per(NOT_PADDED),
        now[NOT_PADDED],
        per(READ_PAST),
        now[READ_PAST],
        now[TAIL_HELD],
        if sites.is_empty() { "none".to_owned() } else { sites.join("; ") },
        per(WINDOWS),
        now[WINDOWS],
        alive_bytes as f64 / 1e6,
    );
}

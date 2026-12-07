use std::collections::{BTreeSet, HashMap};
use std::sync::Mutex;

use super::PAGE;

/// (site, first page, last page, failed) -> calls since the last report.
static CALLS: Mutex<Option<HashMap<(u8, usize, usize, bool), u64>>> = Mutex::new(None);

/// (first page, last page) -> the spans `(start, end)` of the host
/// copies asked about in that range since the last report (at most
/// [`SPANS`]), and whether others were left out.
type Covered = HashMap<(usize, usize), (BTreeSet<(usize, usize)>, bool)>;
static COVERED: Mutex<Option<Covered>> = Mutex::new(None);

/// The spans kept per range.
const SPANS: usize = 4;

pub(super) fn note(site: u8, first: usize, last: usize, failed: bool) {
    let mut map = CALLS.lock().unwrap_or_else(|e| e.into_inner());
    *map.get_or_insert_with(HashMap::new).entry((site, first, last, failed)).or_insert(0) += 1;
}

/// A host copy's span `[start, end)` was asked about in the kernel call
/// over pages `[first, last)`.
pub(super) fn covered(first: usize, last: usize, start: usize, end: usize) {
    let mut map = COVERED.lock().unwrap_or_else(|e| e.into_inner());
    let (spans, more) = map.get_or_insert_with(HashMap::new).entry((first, last)).or_default();
    if spans.len() < SPANS || spans.contains(&(start, end)) {
        spans.insert((start, end));
    } else {
        *more = true;
    }
}

/// The spans `ranges` of an asking ahead, each under the page range of
/// `ahead` (the kernel calls that asking made) that holds it.
pub(super) fn covering(ahead: &[(usize, usize)], ranges: &[(usize, usize)]) {
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if let Some(&(a, b)) = ahead.iter().find(|&&(a, b)| a <= first && last <= b) {
            covered(a, b, start, end);
        }
    }
}

/// A span in words: its start and size, and the creation it lies in
/// (`crate::bufobj::seen`: start, size, flags, what became of it, its
/// creator), or none.
fn span_words(start: usize, end: usize) -> String {
    let at = format!("{start:#x}+{:#x}", end - start);
    match crate::bufobj::seen::holding(start) {
        Some(d) if d.start == start && d.len == end - start => format!("{at}, the creation of {}", d.words()),
        Some(d) => format!("{at}, in the creation of {}", d.words()),
        None => format!("{at}, in no creation"),
    }
}

/// The ranges asked most since the last report, with where they lie and
/// the copies asked about in them.
pub(crate) fn report(frames: f64) {
    let Some(map) = CALLS.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
    let covered = COVERED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let total: u64 = map.values().sum();
    let mut rows: Vec<_> = map.into_iter().collect();
    rows.sort_by_key(|&(k, n)| (std::cmp::Reverse(n), k));
    let distinct = rows.len();
    let words: Vec<String> = rows
        .iter()
        .take(16)
        .map(|&((site, first, last, failed), n)| {
            let (start, len) = (first * PAGE, (last - first) * PAGE);
            let copies = match covered.get(&(first, last)) {
                Some((spans, more)) if !spans.is_empty() => format!(
                    "copies {}{}",
                    spans.iter().map(|&(a, b)| span_words(a, b)).collect::<Vec<_>>().join(" | "),
                    if *more { " | and others" } else { "" },
                ),
                _ => "no copy named".to_owned(),
            };
            format!(
                "{:.2} a frame {start:#x}+{len:#x} {} ({}{}; {copies})",
                n as f64 / frames,
                if site == 0 { "in the submission's one asking" } else { "by a refresh alone" },
                crate::regions::describe(crate::regions::base_of(start)),
                if failed { ", refused by the kernel" } else { "" },
            )
        })
        .collect();
    tracing::debug!(
        "  write watch calls by the range asked, per frame {:.1} over {distinct} distinct ranges; the most asked: {}",
        total as f64 / frames,
        words.join("; "),
    );
}

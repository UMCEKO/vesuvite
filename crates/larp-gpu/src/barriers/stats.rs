use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::Global;

pub(crate) const CALLS: usize = 0;
pub(crate) const BUFFER_ENTRIES: usize = 1;
pub(crate) const TEXTURE_ENTRIES: usize = 2;
pub(crate) const PASSED: usize = 3;
pub(crate) const DROPPED_BEFORE: usize = 4;
pub(crate) const DROPPED_AFTER: usize = 5;
pub(crate) const EMPTY_CALLS: usize = 6;
pub(crate) const UNKNOWN_GROUPS: usize = 7;
pub(crate) const UNKNOWN_VALUES: usize = 8;
pub(crate) const CALLS_ORDERING_INDIRECT: usize = 9;
pub(crate) const INDIRECT_FIRST: usize = 10;
pub(crate) const INDIRECT_BOUND_ORDERED: usize = 11;
pub(crate) const INDIRECT_BOUND_OPEN: usize = 12;
pub(crate) const INDIRECT_ELSEWHERE: usize = 13;
pub(crate) const INDIRECT_CLAMPED: usize = 14;
pub(crate) const SITE_TITLE: usize = 15;
pub(crate) const SITE_COPY_BEFORE: usize = 16;
pub(crate) const SITE_COPY_BETWEEN: usize = 17;
pub(crate) const SITE_COPY_AFTER: usize = 18;
pub(crate) const SITE_DUMP: usize = 19;
pub(crate) const SITE_SYNC: usize = 20;
pub(crate) const BETWEEN_DRAWS: usize = 21;
pub(crate) const SYNC_418: usize = 22;
pub(crate) const SYNC_420: usize = 23;
pub(crate) const SITE_CLAMP_AFTER: usize = 24;
pub(crate) const UNORDERED_INDIRECT: usize = 25;
pub(crate) const UNORDERED_OTHER: usize = 26;
pub(crate) const ANY_ACCESS: usize = 27;
pub(crate) const TEXTURES_PASSED: usize = 28;
pub(crate) const TEXTURES_REFUSED: usize = 29;
pub(crate) const BRACKETS: usize = 30;
pub(crate) const TWINS_IN: usize = 31;
pub(crate) const TWINS_OUT: usize = 32;
pub(crate) const TWINS_NOT: usize = 33;
const COUNTERS: usize = 34;

static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
/// Entries by their four values (all read, kept or not).
pub(crate) static PAIRS: Mutex<Option<HashMap<Global, u64>>> = Mutex::new(None);
/// Buffer entries by the object they name.
pub(crate) static OBJECTS: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

pub(crate) fn add(c: usize, n: u64) {
    COUNT[c].fetch_add(n, Relaxed);
}

/// What the title's barriers said of a texture a command of the
/// title's uses (`super::used`). The last one in the same list: left the
/// whole texture in a layout that holds the use; in one that does not;
/// named a range of its subresources. With none in the list yet, the
/// last one of the lists submitted before it (`super::submitted`), the
/// same three. Or no barrier of the title's in a list submitted before
/// named the texture.
#[derive(Clone, Copy)]
pub(crate) enum Moved {
    Stated = 0,
    Other = 1,
    Ranged = 2,
    EarlierStated = 3,
    EarlierOther = 4,
    EarlierRanged = 5,
    Never = 6,
}
/// The uses by their place in the code and [`Moved`].
pub(crate) static MOVED: Mutex<Option<HashMap<(&'static str, u32), [u64; 7]>>> = Mutex::new(None);
/// Those of [`Moved::Other`] and [`Moved::EarlierOther`] by the
/// title's layout and the host state the use needs.
pub(crate) static MOVED_OTHER: Mutex<Option<HashMap<(u32, u32), u64>>> = Mutex::new(None);
/// The textures a title barrier named in a list submitted so far, each
/// with the layout the last one left the whole of it in (none: it named
/// a range), in the order of submission. By the resource object's
/// address: one made again at an address has what was said of the one
/// before.
pub(crate) static NAMED: Mutex<Option<HashMap<usize, Option<u32>>>> = Mutex::new(None);

/// The barrier lines of the diagnostics report, per frame.
pub(crate) fn report(frames: f64) {
    let c: Vec<f64> = COUNT.iter().map(|a| a.swap(0, Relaxed) as f64 / frames).collect();
    let pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let objects = OBJECTS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut objects: Vec<(usize, u64)> = objects.into_iter().collect();
    objects.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    let most = objects.first().map_or_else(
        || "none".to_owned(),
        |&(object, n)| {
            let size = crate::resource::buffer_bytes(object as crate::object::This)
                .map_or_else(|| "not a title buffer now".to_owned(), |(_, size)| format!("{size:#x} bytes"));
            format!("{:.1} name the most-named object {object:#x} ({size})", n as f64 / frames)
        },
    );
    let others: u64 = objects.iter().skip(1).map(|&(_, n)| n).sum();
    tracing::debug!(
        "  title barriers per frame: {:.1} calls ({:.1} with nothing passed to the host, {:.1} with an entry \
             ordering execute-indirect after it); entries {:.1} buffer, {:.1} texture; of the buffer entries {:.1} \
             kept as global barriers ({:.1} of them given any access, their pair being none a global barrier takes), \
             dropped {:.1} with SyncBefore NONE and {:.1} with SyncAfter NONE; of the texture entries {:.1} passed as \
             texture barriers on their host textures and {:.1} not (the host refused the texture; must be 0); {:.1} \
             groups of an unknown type or count and {:.1} entries with a value outside the title's mappings, each \
             made a full barrier; of the buffer entries {most}, {:.1} name {} other objects",
        c[CALLS],
        c[EMPTY_CALLS],
        c[CALLS_ORDERING_INDIRECT],
        c[BUFFER_ENTRIES],
        c[TEXTURE_ENTRIES],
        c[PASSED],
        c[ANY_ACCESS],
        c[DROPPED_BEFORE],
        c[DROPPED_AFTER],
        c[TEXTURES_PASSED],
        c[TEXTURES_REFUSED],
        c[UNKNOWN_GROUPS],
        c[UNKNOWN_VALUES],
        others as f64 / frames,
        objects.len().saturating_sub(1),
    );
    tracing::debug!(
        "  the layer's own on title textures per frame: {:.1} subresource ranges taken to a copy layout and back at \
             a submission (uploads, the copy back, the capture, the present); at the title's barriers of depth \
             textures with a colour twin, {:.1} twins given what the depth texture holds (entering UNORDERED_ACCESS) \
             and {:.1} depth textures what the twin holds (leaving it), {:.1} not given (a range of a depth texture \
             with a stencil plane; must be 0)",
        c[BRACKETS],
        c[TWINS_IN],
        c[TWINS_OUT],
        c[TWINS_NOT],
    );
    {
        let moved = MOVED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let other = MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut sites: Vec<((&'static str, u32), [u64; 7])> = moved.into_iter().collect();
        sites.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
        let mut all = [0u64; 7];
        for (_, n) in &sites {
            for (a, n) in all.iter_mut().zip(n) {
                *a += n;
            }
        }
        let per = |n: u64| n as f64 / frames;
        let row = |n: &[u64; 7]| {
            let n: Vec<String> = n.iter().map(|&n| format!("{:.1}", per(n))).collect();
            n.join(" / ")
        };
        let by_site: Vec<String> = sites
            .iter()
            .take(16)
            .map(|((file, line), n)| format!("{}:{line} {}", file.rsplit(['/', '\\']).next().unwrap_or(file), row(n)))
            .collect();
        let mut other: Vec<((u32, u32), u64)> = other.into_iter().collect();
        other.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let other: Vec<String> = other
            .iter()
            .take(8)
            .map(|((layout, wanted), n)| {
                format!("layout {} for state {wanted:#x} {:.1}", super::layout_name(*layout), per(*n))
            })
            .collect();
        tracing::debug!(
            "  uses of title textures by the title's commands per frame (once a list and texture and kind of use), by \
                 what the title's barriers said of the texture (its last one in the same list left the whole texture \
                 in a layout that holds the use / in one that does not / named a range of it / none in the list yet, \
                 and the last one of the lists submitted before it left it in a layout that holds the use / in one \
                 that does not / named a range of it / no title barrier submitted before named it: a texture the \
                 title does not track, in the common layout): {} in all; by the use's place in the code: {}; those \
                 in a layout that does not hold the use (must be none): {}",
            row(&all),
            by_site.join("; "),
            if other.is_empty() { "none".to_owned() } else { other.join(", ") },
        );
    }
    let mut pairs: Vec<(Global, u64)> = pairs.into_iter().collect();
    pairs.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    let all = pairs.len();
    let top: Vec<String> =
        pairs.iter().take(10).map(|(g, n)| format!("{} {:.1}", g.text(), *n as f64 / frames)).collect();
    tracing::debug!(
        "  title barrier entries per frame by their values, the ten most frequent of {all}: {}",
        top.join(", ")
    );
    tracing::debug!(
        "  indirect executions of the title's own record per frame, by what orders the record: {:.1} unclamped \
             with the record in a UAV range bound earlier in its host list, {:.1} of them with a title barrier \
             ordering execute-indirect after the last such bind and {:.1} with none; {:.1} unclamped with the record \
             bound as a UAV nowhere earlier in its host list (written in another list or not by a shader: the dump's \
             scan places them); {:.1} clamped; {:.1} the first of their host list",
        c[INDIRECT_BOUND_ORDERED] + c[INDIRECT_BOUND_OPEN],
        c[INDIRECT_BOUND_ORDERED],
        c[INDIRECT_BOUND_OPEN],
        c[INDIRECT_ELSEWHERE],
        c[INDIRECT_CLAMPED],
        c[INDIRECT_FIRST],
    );
    tracing::debug!(
        "  commands per frame binding an unordered access view that a command which may store bound earlier in \
             the same host list, with no barrier call between: {:.1} indirect executions, {:.1} draws and dispatches \
             (views: textures by resource, buffers by title range, root views by address and set size, a table \
             entry's first view; views a program picks from the heap by index are not seen)",
        c[UNORDERED_INDIRECT],
        c[UNORDERED_OTHER],
    );
    tracing::debug!(
        "  host barrier calls per frame by site: {:.1} for the title's groups, {:.1} before, {:.1} between and \
             {:.1} after copies on the card, {:.1} before the dump's copies, {:.1} for pipeline syncs, {:.1} after a \
             clamp; {:.1} of these between \
             two draws of one target set in a host list (an upper bound on the render passes they end); pipeline \
             syncs seen: {:.1} 0x420, {:.1} 0x418",
        c[SITE_TITLE],
        c[SITE_COPY_BEFORE],
        c[SITE_COPY_BETWEEN],
        c[SITE_COPY_AFTER],
        c[SITE_DUMP],
        c[SITE_SYNC],
        c[SITE_CLAMP_AFTER],
        c[BETWEEN_DRAWS],
        c[SYNC_420],
        c[SYNC_418],
    );
}

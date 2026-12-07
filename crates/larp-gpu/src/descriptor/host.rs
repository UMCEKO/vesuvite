//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). A view heap holds the title's slots in the title's order
//! (slot `i` made from what the title wrote at slot `i`, when it writes it:
//! view creation and descriptor copies), for the indices shaders compute
//! into the heap; then the slots of the lists a draw's view tables are read
//! through (`crate::draw`, `table_lists`): a null slot, the single slots lists and root views take, and the
//! staged views (`super::stage`). A sampler heap holds the title's samplers
//! in the title's order, made again when a draw reads one through a table
//! and finds the slot changed.

#[cfg(windows)]
pub(crate) use win::*;
#[cfg(windows)]
pub(super) use win::{
    Kept, NotFed, fed_bytes, make, null_for, null_view, title_end, write_shift,
};
#[cfg(all(windows, feature = "diagnostics"))]
pub(super) use win::shifts_line;

#[cfg(target_os = "linux")]
pub(crate) use linux::*;
#[cfg(target_os = "linux")]
pub(super) use linux::{
    Kept, NotFed, fed_bytes, make, null_for, null_view, title_end, write_shift,
};
#[cfg(all(target_os = "linux", feature = "diagnostics"))]
pub(super) use linux::shifts_line;

#[cfg(windows)]
mod stripes;

fn parse_copy_memo(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|v| {
        v.eq_ignore_ascii_case("1")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
    })
}

/// Whether opt-in per-list thread-local buffer copy memoization (`find_in_list`)
/// is enabled (`LARP_COPY_MEMO`, default off / `0`; `1`/`on`/`true`/`yes` enables).
pub(crate) fn copy_memo() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_copy_memo(std::env::var("LARP_COPY_MEMO").ok().as_deref());
        if on {
            tracing::info!("descriptor: LARP_COPY_MEMO=1, per-list weak shadow copy memo enabled");
        }
        on
    })
}

/// Slots in a thread's per-list shadow lookup memo ([`CopyMemo`]).
const LIST_MEMO_SLOTS: usize = 64;

/// Direct-mapped per-list shadow lookup cache invalidated whenever the active
/// list, shadow stage sequence (`crate::descriptor::stage::seq`), or frame
/// counter (`crate::frame::current`) advances.
///
/// Stores `Weak<T>` rather than `Arc<T>` so thread-local slots never elevate
/// `Arc::strong_count` above 1 or pin idle streaming windows across threads
/// when a command list is closed or reset on another thread.
struct CopyMemo<T> {
    list: usize,
    seq: u64,
    frame: u64,
    slots: Vec<Option<(u64, u64, std::sync::Weak<T>)>>,
    filled: usize,
}

impl<T> Default for CopyMemo<T> {
    fn default() -> Self {
        Self { list: 0, seq: 0, frame: 0, slots: Vec::new(), filled: 0 }
    }
}

impl<T> CopyMemo<T> {
    fn clear(&mut self) {
        if self.filled > 0 {
            self.slots.iter_mut().for_each(|s| *s = None);
            self.filled = 0;
        }
        self.list = 0;
    }

    fn clear_for(&mut self, list: usize) {
        if list == 0 || self.list == list {
            self.clear();
        }
    }

    fn slot_index(address: u64, len: u64) -> usize {
        let h = (address ^ (address >> 17) ^ len.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h >> 58) as usize) % LIST_MEMO_SLOTS
    }

    fn get_or_insert_with(
        &mut self,
        list: usize,
        seq_before: u64,
        frame_before: u64,
        address: u64,
        len: u64,
        mut read_seq: impl FnMut() -> u64,
        mut read_frame: impl FnMut() -> u64,
        on_hit: impl FnOnce(&T),
        lookup: impl FnOnce(u64, u64) -> Option<std::sync::Arc<T>>,
    ) -> Option<std::sync::Arc<T>> {
        if self.list != list || self.seq != seq_before || self.frame != frame_before {
            self.clear();
            self.list = list;
            self.seq = seq_before;
            self.frame = frame_before;
        }
        if self.slots.is_empty() {
            self.slots.resize_with(LIST_MEMO_SLOTS, || None);
        }
        let i = Self::slot_index(address, len);
        if let Some((a, l, weak)) = &self.slots[i]
            && *a == address
            && *l == len
        {
            if let Some(arc) = weak.upgrade() {
                if read_seq() == seq_before && read_frame() == frame_before {
                    on_hit(&arc);
                    return Some(arc);
                }
                self.clear_for(list);
                drop(arc);
                return lookup(address, len);
            }
            self.slots[i] = None;
            self.filled -= 1;
        }
        let found = lookup(address, len)?;
        if read_seq() == seq_before && read_frame() == frame_before {
            if self.slots[i].is_none() {
                self.filled += 1;
            }
            self.slots[i] = Some((address, len, std::sync::Arc::downgrade(&found)));
        } else {
            self.clear_for(list);
        }
        Some(found)
    }
}

thread_local! {
    /// Address of the `HostList` whose draw/dispatch this thread is binding
    /// (`draw::State::bind`), or 0 outside a bind scope.
    static MEMO_LIST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Per-thread weak memo of `crate::shadow::find` lookups scoped to a single
    /// list, stage sequence, and frame.
    static COPY_MEMO: std::cell::RefCell<CopyMemo<crate::shadow::Shadow>> =
        std::cell::RefCell::new(CopyMemo::default());
}

/// RAII guard restoring [`MEMO_LIST`] when a bind scope exits.
/// Holds `None` when `LARP_COPY_MEMO` is disabled so neither entry nor drop
/// touches `MEMO_LIST` TLS.
pub(crate) struct MemoScope(Option<usize>);

impl Drop for MemoScope {
    fn drop(&mut self) {
        if let Some(prev) = self.0 {
            MEMO_LIST.set(prev);
        }
    }
}

#[inline]
fn memo_scope_with(list: usize, enabled: bool) -> MemoScope {
    if !enabled {
        return MemoScope(None);
    }
    let prev = MEMO_LIST.get();
    MEMO_LIST.set(list);
    MemoScope(Some(prev))
}

/// Scopes [`find_in_list`] lookups on this thread to `list` until dropped.
/// Returns a no-op guard without touching TLS when `LARP_COPY_MEMO` is off.
#[inline]
pub(crate) fn memo_scope(list: usize) -> MemoScope {
    memo_scope_with(list, copy_memo())
}

/// Clears this thread's [`CopyMemo`] if it currently holds entries for `list`
/// (or unconditionally when `list == 0`).
#[inline]
pub(crate) fn clear_list_memo(list: usize) {
    if !copy_memo() {
        return;
    }
    COPY_MEMO.with(|m| m.borrow_mut().clear_for(list));
}

/// Looks up a title-memory shadow copy via the fed-heap fast path and this
/// thread's per-list weak [`CopyMemo`] while inside [`memo_scope`] and
/// `LARP_COPY_MEMO=1`; falls back directly to [`crate::shadow::find`] without
/// touching TLS when `LARP_COPY_MEMO` is off (default) or outside a bind scope.
#[track_caller]
pub(crate) fn find_in_list(address: u64, len: u64) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    if !copy_memo() {
        return crate::shadow::find(address, len);
    }
    let list = MEMO_LIST.get();
    if list == 0 {
        return crate::shadow::find(address, len);
    }
    if let Some(fed) = crate::heapfeed::copy_holding(address, len) {
        return Some(fed.clone());
    }
    let seq_before = crate::descriptor::stage::seq();
    let frame_before = crate::frame::current();
    COPY_MEMO.with(|m| {
        m.borrow_mut().get_or_insert_with(
            list,
            seq_before,
            frame_before,
            address,
            len,
            crate::descriptor::stage::seq,
            crate::frame::current,
            |shadow| shadow.used_again(),
            crate::shadow::find,
        )
    })
}

#[cfg(windows)]
mod win;

#[cfg(target_os = "linux")]
mod linux;

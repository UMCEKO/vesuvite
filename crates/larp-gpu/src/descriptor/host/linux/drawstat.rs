use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) const TABLES: usize = 0;
pub(crate) const TABLES_T: usize = 1;
pub(crate) const LOOKED: usize = 2;
pub(crate) const MADE: usize = 3;
pub(crate) const MADE_BUFFERS: usize = 4;
pub(crate) const MADE_T: usize = 5;
pub(crate) const LOCK_WAITS: usize = 6;
pub(crate) const LOCK_T: usize = 7;
pub(crate) const READABLE: usize = 8;
pub(crate) const READABLE_T: usize = 9;
pub(crate) const BUFFER_OWNED: usize = 10;
pub(crate) const BUFFER_REFRESH: usize = 11;
pub(crate) const BUFFER_NONE: usize = 12;
pub(crate) const TEXTURE: usize = 13;
pub(crate) const TEXTURE_UNORDERED: usize = 15;
pub(crate) const OTHER: usize = 16;
pub(crate) const FIND_ROOT_SRV: usize = 17;
pub(crate) const SLOTS_ROOT_UAVS: usize = 18;
pub(crate) const LIST_BINDS: usize = 19;
pub(crate) const LIST_T: usize = 20;
pub(crate) const LIST_NONE: usize = 21;
pub(crate) const LIST_DROPPED: usize = 22;
pub(crate) const LIST_TABLES: usize = 23;
pub(crate) const LIST_STAGED: usize = 24;
pub(crate) const LIST_CONSTANT: usize = 25;
pub(crate) const LIST_SINGLE: usize = 26;
pub(crate) const LIST_NULL: usize = 27;
pub(crate) const LIST_ELSEWHERE: usize = 28;
pub(crate) const LIST_SINGLES: usize = 29;
pub(crate) const FINDS: usize = 30;
pub(crate) const FIND_KINDS: usize = 8;
pub(crate) const RESOLVED_STAGED: usize = 38;
pub(crate) const RESOLVED_MEMO: usize = 39;
pub(crate) const CHECK_COMPARED: usize = 40;
pub(crate) const CHECK_DIFFERENT: usize = 41;
pub(crate) const CHECK_DIFFERENT_TOLD: usize = 42;
pub(crate) const TEXTURE_RESOLVED: usize = 43;
pub(crate) const TEXTURE_CHECK_COMPARED: usize = 44;
pub(crate) const TEXTURE_CHECK_DIFFERENT: usize = 45;
pub(crate) const TARGETS_NOTED: usize = 46;
pub(crate) const TARGETS_SKIPPED: usize = 47;
pub(crate) const TARGETS_COMPARED: usize = 48;
pub(crate) const TARGETS_DIFFERENT: usize = 49;
pub(crate) const REFRESHES: usize = 53;
pub(crate) const COPIES_HELD: usize = 54;
pub(crate) const COPIES_HELD_AGAIN: usize = 55;
pub(crate) const REPEAT_COMPARED: usize = 56;
pub(crate) const REPEAT_DIFFERENT: usize = 57;
pub(crate) const SIGHTS: usize = 58;
pub(crate) const CONSTANTS_OFF_256: usize = 64;
pub(crate) const CONSTANTS_NOT_VIEWED: usize = 65;
pub(crate) const CONSTANTS_FILLED: usize = 66;
pub(crate) const CONSTANTS_MADE: usize = 67;
pub(crate) const CONSTANTS_OTHER_RECORD: usize = 68;
pub(crate) const CONSTANTS_OTHER_KIND: usize = 69;
pub(crate) const CONSTANTS_NULL: usize = 70;
pub(crate) const OWNED_FIRST: usize = 71;
pub(crate) const OWNED_AGAIN: usize = 72;
pub(crate) const OWNED_OBJECT: usize = 73;
pub(crate) const UNORDERED_DECLARED: usize = 74;
pub(crate) const RESOLVED_FED: usize = 75;
pub(crate) const TEXTURE_KEPT: usize = 76;

static TOTAL: [AtomicU64; 77] = [const { AtomicU64::new(0) }; 77];

pub(crate) fn ticks() -> u64 {
    crate::host::now_us()
}
pub(crate) fn add(what: usize, n: u64) {
    if let Some(c) = TOTAL.get(what) {
        c.fetch_add(n, Relaxed);
    }
}
pub(crate) fn free_left(_free: u32) {}
pub(crate) struct Span(usize, usize, u64);
pub(crate) fn span(count: usize, time: usize) -> Span {
    Span(count, time, ticks())
}
impl Drop for Span {
    fn drop(&mut self) {
        add(self.0, 1);
        add(self.1, ticks().saturating_sub(self.2));
    }
}
pub(crate) fn line(_frames: f64) {}

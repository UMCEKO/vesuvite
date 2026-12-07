#[allow(unused_imports)]
use super::*;

// Per-frame counts.
pub(super) const BLOCKS_CPU: usize = 0;
pub(super) const BLOCKS_GPU: usize = 1;
pub(super) const SLOTS_CPU: usize = 2;
pub(super) const SLOTS_GPU: usize = 3;
pub(super) const FREED_CPU: usize = 5;
pub(super) const FREED_GPU: usize = 6;
pub(super) const FREED_SLOTS_CPU: usize = 7;
pub(super) const FREED_SLOTS_GPU: usize = 8;
pub(super) const SMALL_PAGES: usize = 10;
pub(super) const SMALL_EMPTIED: usize = 11;
pub(super) const MADE_SMALL: usize = 12;
pub(super) const TRIMS: usize = 13;
pub(super) const REFUSED_BUDGET: usize = 14;
pub(super) const REFUSED_MAPS: usize = 15;
pub(super) const REFUSED_ROOM: usize = 16;
pub(super) const RESTED: usize = 21;
pub(super) const COMMITS: usize = 22;
pub(super) const DECOMMITS: usize = 23;
/// Nanoseconds in the system's commits and decommits.
pub(super) const SYSTEM_NS: usize = 24;
/// Asks whether a storage read writes a block ([`State::written`]), and
/// the nanoseconds in them.
pub(super) const IN_FLIGHT_ASKS: usize = 25;
pub(super) const IN_FLIGHT_NS: usize = 26;
/// The bytes asked for by the hand-outs refused for the budget and for room
/// (a refused map's estimate; a refused chunk's blocks or slots).
pub(super) const REFUSED_BUDGET_BYTES: usize = 27;
pub(super) const REFUSED_ROOM_BYTES: usize = 28;
pub(super) const COUNTS: usize = 29;

pub(super) static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
pub(super) static BREACHES: AtomicU64 = AtomicU64::new(0);
/// Bytes of the arena committed now.
pub(super) static COMMITTED: AtomicU64 = AtomicU64::new(0);

pub(super) fn add(i: usize, n: u64) {
    FRAME[i].fetch_add(n, Relaxed);
}

/// A hand-out of `bytes` refused for the reason `i` ([`REFUSED_BUDGET`] or
/// [`REFUSED_ROOM`]): counted, and its bytes summed.
pub(super) fn refuse(i: usize, bytes: u64) {
    add(i, 1);
    add(if i == REFUSED_BUDGET { REFUSED_BUDGET_BYTES } else { REFUSED_ROOM_BYTES }, bytes);
}

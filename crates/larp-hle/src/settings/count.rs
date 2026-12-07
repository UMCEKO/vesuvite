use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use larp_game::hooks::SettingsManager;

/// The manager's offsets, read at every entry without the state's lock.
pub(super) static TABLE: OnceLock<&'static SettingsManager> = OnceLock::new();
/// Updates entered, and times the update's condition was asked.
static CALLS: AtomicU64 = AtomicU64::new(0);
static ASKED: AtomicU64 = AtomicU64::new(0);
/// Of them, with the pending flag set and with the restart flag set at
/// entry, whether or not a change of ours waited.
static PENDING: AtomicU64 = AtomicU64::new(0);
static RESTART: AtomicU64 = AtomicU64::new(0);
/// Of them, with a change of ours waiting, and of those held by a flag.
static WAITING: AtomicU64 = AtomicU64::new(0);
static HELD: AtomicU64 = AtomicU64::new(0);
/// Sets of ours given, and of those the title took as no change.
static GIVEN: AtomicU64 = AtomicU64::new(0);
static UNCHANGED: AtomicU64 = AtomicU64::new(0);

/// At the update's entry.
///
/// # Safety
/// As [`super::updating`].
pub(super) unsafe fn entered(manager: usize) {
    CALLS.fetch_add(1, Relaxed);
    let Some(m) = TABLE.get() else { return };
    // SAFETY: the manager's flag bytes (the caller; offsets of the table).
    let (pending, restart) = unsafe {
        (
            ((manager + m.pending_flag_at) as *const u8).read() != 0,
            ((manager + m.restart_flag_at) as *const u8).read() != 0,
        )
    };
    PENDING.fetch_add(u64::from(pending), Relaxed);
    RESTART.fetch_add(u64::from(restart), Relaxed);
}

pub(super) fn asked() {
    ASKED.fetch_add(1, Relaxed);
}

pub(super) fn waiting() {
    WAITING.fetch_add(1, Relaxed);
}

pub(super) fn held() {
    HELD.fetch_add(1, Relaxed);
}

pub(super) fn given(changed: bool) {
    GIVEN.fetch_add(1, Relaxed);
    UNCHANGED.fetch_add(u64::from(!changed), Relaxed);
}

/// The report's line: when the update ran or a change of ours waits.
pub(super) fn report() {
    let take = |c: &AtomicU64| c.swap(0, Relaxed);
    let (calls, asked) = (take(&CALLS), take(&ASKED));
    let (pending, restart) = (take(&PENDING), take(&RESTART));
    let (waiting, held) = (take(&WAITING), take(&HELD));
    let (given, unchanged) = (take(&GIVEN), take(&UNCHANGED));
    let queued = super::QUEUED.load(Relaxed);
    if calls == 0 && given == 0 && !queued {
        return;
    }
    tracing::debug!(
        "settings manager's update since the last report: {calls} calls, at entry the pending flag set in \
         {pending} and the restart flag in {restart}; its condition asked {asked} times, {waiting} with a \
         change of ours waiting, {held} of them held by a flag; {given} sets given ({unchanged} taken as no \
         change); a change of ours waiting now: {}",
        if queued { "yes" } else { "no" }
    );
}

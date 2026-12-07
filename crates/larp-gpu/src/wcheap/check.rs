use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{inside, open, registry};

static CHECKS: AtomicU64 = AtomicU64::new(0);
static CHECK_BYTES: AtomicU64 = AtomicU64::new(0);
static CHANGED: AtomicU64 = AtomicU64::new(0);
static UNREADABLE: AtomicU64 = AtomicU64::new(0);

/// The hash of `[memory, memory + len)` of title memory now; `None` if a
/// page of it cannot be read.
fn read(memory: usize, len: usize) -> Option<u64> {
    let mut bytes = vec![0u8; len];
    if !crate::host::read_title(memory as *const u8, &mut bytes) {
        return None;
    }
    CHECK_BYTES.fetch_add(len as u64, Relaxed);
    Some(crate::bufobj::check::hash(&bytes))
}

/// Whether a write lock open now shares a byte with `[memory, memory + len)`.
fn locked(memory: usize, len: usize) -> bool {
    inside(&open(), memory, memory + len, |v| v.end) > 0
}

/// The taken ring member at `memory` holds the bytes of its last event:
/// hashed now.
pub(super) fn now(memory: usize) {
    let Some((len, events)) =
        registry().get(&memory).filter(|b| b.taken && b.ring).map(|b| (b.len, b.write_locks + b.lock_uploads))
    else {
        return;
    };
    let sum = read(memory, len);
    if sum.is_none() {
        UNREADABLE.fetch_add(1, Relaxed);
    }
    if let Some(b) = registry().get_mut(&memory) {
        b.check = Some((events, sum));
    }
}

/// Once a frame (`crate::bufobj::check::sweep`): each taken ring member
/// with no write lock open is hashed again and held against the hash of
/// its last event. A lock or an event while hashing leaves it unjudged.
pub(crate) fn sweep() {
    let todo: Vec<(usize, usize, u64, u64)> = registry()
        .iter()
        .filter(|(_, b)| b.taken && b.ring)
        .filter_map(|(&m, b)| match b.check {
            Some((events, Some(kept))) => Some((m, b.len, events, kept)),
            _ => None,
        })
        .collect();
    for (memory, len, events, kept) in todo {
        if locked(memory, len) {
            continue;
        }
        let sum = read(memory, len);
        CHECKS.fetch_add(1, Relaxed);
        let same = registry().get(&memory).is_some_and(|b| b.write_locks + b.lock_uploads == events);
        if !same || locked(memory, len) {
            continue;
        }
        if sum.is_some_and(|sum| sum != kept) {
            changed(memory);
        }
    }
}

/// The taken ring member at `memory` changed with no event: counted, said
/// once per creation chain, and hashed again.
fn changed(memory: usize) {
    CHANGED.fetch_add(1, Relaxed);
    let Some((len, bind, chain)) = registry().get(&memory).map(|b| (b.len, b.bind, b.chain)) else { return };
    now(memory);
    static SAID: std::sync::Mutex<Vec<[u64; crate::writers::DEPTH]>> = std::sync::Mutex::new(Vec::new());
    let first = {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        let first = !said.contains(&chain);
        if first {
            said.push(chain);
        }
        first
    };
    if first {
        tracing::warn!(
            address = format_args!("{memory:#x}"),
            size = len,
            bind = format_args!("{bind:#x}"),
            created_by = crate::writers::chain_text(&chain),
            "write-combined heap: a ring member the GPU owns changed in title memory with no event of the title's \
                 (a CPU write with no lock; said once per creation chain; counted)"
        );
    }
}

/// The check's line (with the taken buffers' lines).
pub(super) fn report(frames: f64) {
    tracing::debug!(
        "  write-combined heap, taken ring members checked per frame: {:.1} hashed \
             again ({:.2} MB read for hashes in all); since the start {} whose title bytes changed with no event (expected \
             0), {} hashes not taken (bytes not readable)",
        CHECKS.swap(0, Relaxed) as f64 / frames,
        CHECK_BYTES.swap(0, Relaxed) as f64 / 1e6 / frames,
        CHANGED.load(Relaxed),
        UNREADABLE.load(Relaxed),
    );
}

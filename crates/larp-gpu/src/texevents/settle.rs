#[allow(unused_imports)]
use super::*;

/// The host state of the registry's textures after a drain.
pub(crate) fn shader_read() -> HostState {
    SHADER_READ
}

/// Diagnostics builds check: the bytes of every entry are hashed at its
/// upload and again, round robin, at the first drain of each frame.
pub(super) const fn check_on() -> bool {
    cfg!(feature = "diagnostics")
}

/// The check's part of a frame: up to `CHECK_BYTES_A_FRAME` of entries'
/// bytes hashed again, each compared with its hash at its upload. A change
/// is followed ([`follow`]): a later event at the entry's address settles
/// it (a creation view written before its bytes, which the swap-in's view
/// supersedes); one with none is a class with no event.
#[cfg(feature = "diagnostics")]
pub(super) fn check(frame: u64) {
    let _zone = larp_tracy::zone!("texture events: check");
    const CHECK_BYTES_A_FRAME: usize = 64 << 20;
    if !check_on() {
        return;
    }
    let reg = registry();
    let batch: Vec<(u64, Arc<Shape>, blake3::Hash, u64)> = {
        let mut cursor = reg.cursor.lock().unwrap_or_else(|e| e.into_inner());
        let (s_idx, a_cur) = *cursor;
        let mut batch = Vec::new();
        let mut sum = 0;
        let mut last = None;
        for step in 0..=ADDR_SHARDS {
            let idx = (s_idx + step) % ADDR_SHARDS;
            let shard = reg.addrs[idx].0.lock.read().unwrap_or_else(|e| e.into_inner());
            let iter_range = if step == 0 {
                shard.ordered_entries.range(a_cur..)
            } else if step == ADDR_SHARDS {
                shard.ordered_entries.range(..a_cur)
            } else {
                shard.ordered_entries.range(..)
            };
            for &a in iter_range {
                if sum >= CHECK_BYTES_A_FRAME {
                    break;
                }
                last = Some((idx, a));
                if let Some(e) = shard.entries.get(&a)
                    && let Some(hash) = e.hash
                {
                    sum += e.shape.size;
                    batch.push((a, e.shape.clone(), hash, e.serial));
                }
            }
            if sum >= CHECK_BYTES_A_FRAME {
                break;
            }
        }
        *cursor = match last {
            Some((idx, a)) => match a.checked_add(1) {
                Some(next) => (idx, next),
                None => ((idx + 1) % ADDR_SHARDS, 0),
            },
            None => (0, 0),
        };
        batch
    };
    let began = std::time::Instant::now();
    for (address, shape, hash, serial) in batch {
        let (now, _) = with_runs(address, shape.size, &shape.runs, Reader::Check, |b| hash_runs(b, &shape.runs));
        add(CHECK_BYTES, shape.runs.iter().map(|r| r.1).sum());
        if now == hash {
            continue;
        }
        let mut shard = reg.addr_bucket(address).lock.write().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = shard.entries.get_mut(&address)
            && e.serial == serial
        {
            e.hash = Some(now);
            let seen = format!("changed {} frames after its event", frame.saturating_sub(e.frame));
            follow(CHANGED, (address, serial), None, frame, seen);
        }
    }
    add(CHECK_US, began.elapsed().as_micros() as u64);
}

/// What an entry is doubted for: its bytes changed after its event (the
/// check), an event named memory it holds, a write of ours landed in it,
/// the levels it shows were not all there at its read.
#[cfg(feature = "diagnostics")]
pub(super) const CHANGED: usize = 0;
#[cfg(feature = "diagnostics")]
pub(super) const OVERLAP: usize = 1;
#[cfg(feature = "diagnostics")]
pub(super) const OWN_WRITE: usize = 2;
#[cfg(feature = "diagnostics")]
pub(super) const NOT_THERE: usize = 3;
#[cfg(feature = "diagnostics")]
pub(super) const DOUBTS: usize = 4;

/// Frames a doubt is followed before it is said to stand: no later event
/// came at the entry's address (or, for an overlap, at either entry's).
#[cfg(feature = "diagnostics")]
pub(super) const WAIT: u64 = 120;

/// A doubt about an entry (address, the number of its event), and for an
/// overlap the other entry; the frame it was found in and what was seen.
#[cfg(feature = "diagnostics")]
pub(super) struct Doubt {
    pub(super) kind: usize,
    pub(super) entry: (u64, u64),
    pub(super) other: Option<(u64, u64)>,
    pub(super) found: u64,
    pub(super) seen: String,
}

#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(super) struct Doubts {
    pub(super) open: Vec<Doubt>,
    /// The open ones and those found standing: a doubt is followed once.
    pub(super) known: std::collections::HashSet<(usize, (u64, u64), Option<(u64, u64)>)>,
}

#[cfg(feature = "diagnostics")]
pub(super) static DOUBTED: Mutex<Option<Doubts>> = Mutex::new(None);

/// Since the start, per kind of doubt: found, settled by a later event at
/// the address, settled by the entry leaving (a release), standing after
/// [`WAIT`] frames, not followed (over the bound); the most frames a
/// settled one took.
#[cfg(feature = "diagnostics")]
pub(super) static FOLLOWED: [[AtomicU64; 7]; DOUBTS] = [const { [const { AtomicU64::new(0) }; 7] }; DOUBTS];
#[cfg(feature = "diagnostics")]
pub(super) const FOUND: usize = 0;
#[cfg(feature = "diagnostics")]
pub(super) const SUPERSEDED: usize = 1;
#[cfg(feature = "diagnostics")]
pub(super) const LEFT: usize = 2;
#[cfg(feature = "diagnostics")]
pub(super) const STANDING: usize = 3;
#[cfg(feature = "diagnostics")]
pub(super) const UNFOLLOWED: usize = 4;
#[cfg(feature = "diagnostics")]
pub(super) const LONGEST: usize = 5;
/// The frames the settled ones took, summed.
#[cfg(feature = "diagnostics")]
pub(super) const TOOK: usize = 6;

/// Doubts followed at once, at most.
#[cfg(feature = "diagnostics")]
pub(super) const OPEN_BOUND: usize = 1 << 16;

/// Follows a doubt about `entry` (and `other`) found in `frame`. Called
/// with the registry's lock held.
#[cfg(feature = "diagnostics")]
pub(super) fn follow(kind: usize, entry: (u64, u64), other: Option<(u64, u64)>, found: u64, seen: String) {
    let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
    let d = d.get_or_insert_with(Doubts::default);
    if !d.known.insert((kind, entry, other)) {
        return;
    }
    FOLLOWED[kind][FOUND].fetch_add(1, Relaxed);
    if d.open.len() >= OPEN_BOUND {
        d.known.remove(&(kind, entry, other));
        FOLLOWED[kind][UNFOLLOWED].fetch_add(1, Relaxed);
        return;
    }
    d.open.push(Doubt { kind, entry, other, found, seen });
}

#[cfg(feature = "diagnostics")]
pub(super) fn settled((address, serial): (u64, u64)) -> Option<bool> {
    let shard = registry().addr_bucket(address).lock.read().unwrap_or_else(|e| e.into_inner());
    match shard.entries.get(&address) {
        Some(e) if e.serial == serial => None,
        Some(_) => Some(true),
        None => Some(false),
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn described_in(shard: &AddrShard, address: u64, frame: u64) -> String {
    const KINDS: [&str; 4] = ["new address", "same address other levels", "same address another texture", "same texture again"];
    match shard.entries.get(&address) {
        Some(e) => format!(
            "{address:#x}+{:#x} (read {:#x}) first level {} of {}, by a {} event {} frames ago (the title's return \
             chain {}), description {:x?}",
            e.shape.len,
            e.shape.size,
            e.first,
            e.shape.layout.desc.mips,
            KINDS[e.kind],
            frame.saturating_sub(e.frame),
            crate::writers::chain_text(&e.chain),
            e.key,
        ),
        None => format!("{address:#x} (no entry)"),
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn described(address: u64, frame: u64) -> String {
    let shard = registry().addr_bucket(address).lock.read().unwrap_or_else(|e| e.into_inner());
    described_in(&shard, address, frame)
}

#[cfg(feature = "diagnostics")]
pub(super) fn settle(frame: u64) {
    let _zone = larp_tracy::zone!("texture events: settle");
    const SAID_BOUND: u64 = 32;
    static SAID: [AtomicU64; DOUBTS] = [const { AtomicU64::new(0) }; DOUBTS];
    let open = {
        let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
        match d.as_mut() {
            Some(d) if !d.open.is_empty() => std::mem::take(&mut d.open),
            _ => return,
        }
    };
    let reg = registry();
    let range = |a: u64| {
        let shard = reg.addr_bucket(a).lock.read().unwrap_or_else(|e| e.into_inner());
        shard.entries.get(&a).map(|e| (a, a + e.shape.len.max(1)))
    };
    let mut kept = Vec::with_capacity(open.len());
    let mut done = Vec::new();
    for doubt in open {
        let answer = match doubt.other {
            Some(other) if doubt.kind == OVERLAP => match (range(doubt.entry.0), range(other.0)) {
                (Some(a), Some(b)) => (a.1 <= b.0 || b.1 <= a.0).then_some(true),
                _ => Some(false),
            },
            _ => settled(doubt.entry),
        };
        let took = frame.saturating_sub(doubt.found);
        let count = &FOLLOWED[doubt.kind];
        match answer {
            Some(superseded) => {
                count[if superseded { SUPERSEDED } else { LEFT }].fetch_add(1, Relaxed);
                count[LONGEST].fetch_max(took, Relaxed);
                count[TOOK].fetch_add(took, Relaxed);
                done.push((doubt.kind, doubt.entry, doubt.other));
            }
            None if took >= WAIT => {
                count[STANDING].fetch_add(1, Relaxed);
                if SAID[doubt.kind].fetch_add(1, Relaxed) < SAID_BOUND {
                    let what = [
                        "an entry's bytes changed after its event and no later event came at its address (a class \
                         with no event)",
                        "an event named memory an entry of another start holds and neither has had a later event \
                         or left (a release with no event, or shown ranges that overlap)",
                        "a write of ours landed in an entry's range and it has had no later event (a level shown \
                         before its bytes, or a release with no event)",
                        "the levels an entry shows were not all there at its read and it has had no later event \
                         or release (zeros shown where the bytes were missing)",
                    ][doubt.kind];
                    tracing::warn!(
                        entry = %described(doubt.entry.0, frame),
                        other = %doubt.other.map_or(String::new(), |(a, _)| described(a, frame)),
                        seen = %doubt.seen,
                        frames_since_found = took,
                        "texture events: {what}, {WAIT} frames on"
                    );
                }
            }
            None => kept.push(doubt),
        }
    }
    let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
    let d = d.get_or_insert_with(Doubts::default);
    for key in done {
        d.known.remove(&key);
    }
    kept.append(&mut d.open);
    d.open = kept;
}

use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};

use super::{CHANGED, CHECK_BYTES, CHECKS, Object, UNREADABLE, add, objects};

/// Title bytes hashed again per frame, at most.
const PER_FRAME: usize = 16 << 20;


pub(crate) fn hash(bytes: &[u8]) -> u64 {
    let h = blake3::hash(bytes);
    let mut first = [0u8; 8];
    first.copy_from_slice(&h.as_bytes()[..8]);
    u64::from_le_bytes(first)
}

/// The hash of `object`'s title bytes now; `None` if a page of them
/// cannot be read.
fn read(object: &Object) -> Option<u64> {
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        s.clear();
        s.resize(object.len, 0);
        crate::finals::reading(crate::finals::Reader::Check);
        if !crate::host::read_title(object.start as *const u8, &mut s) {
            return None;
        }
        add(CHECK_BYTES, object.len as u64);
        Some(hash(&s))
    })
}

/// `object`'s title bytes are as its last event left them: hashed now.
pub(crate) fn now(object: &Object) {
    let events = object.events.load(Relaxed);
    let sum = read(object);
    if sum.is_none() {
        add(UNREADABLE, 1);
    }
    *object.check.lock().unwrap_or_else(|e| e.into_inner()) = Some((events, sum));
}

/// `bytes`, read from `object`'s title memory just now, went up.
pub(crate) fn sent(object: &Object, bytes: &[u8]) {
    let events = object.events.load(Relaxed);
    *object.check.lock().unwrap_or_else(|e| e.into_inner()) = Some((events, Some(hash(bytes))));
}

/// Where the sweep goes on from, and the frame it last ran in.
static CURSOR: Mutex<(usize, u64)> = Mutex::new((0, u64::MAX));

/// Once a frame (called at each submission): up to [`PER_FRAME`] bytes
/// of objects with no write lock open hashed again, in address order
/// from where the last sweep stopped, and held against the hash of
/// their last event. A lock opened or an event made while hashing
/// leaves the object unjudged.
pub(crate) fn sweep() {
    let frame = crate::frame::current();
    let from = {
        let mut c = CURSOR.lock().unwrap_or_else(|e| e.into_inner());
        if c.1 == frame {
            return;
        }
        c.1 = frame;
        c.0
    };
    // The ring members the GPU owns in the write-combined heap, by the
    // same rule.
    crate::wcheap::check::sweep();
    let mut todo: Vec<Arc<Object>> = Vec::new();
    let mut bytes = 0usize;
    let mut next = 0usize;
    {
        let map = objects();
        for (&start, o) in map.range(from..).chain(map.range(..from)) {
            if bytes >= PER_FRAME {
                next = start;
                break;
            }
            if !o.in_class() || o.lock_open() {
                continue;
            }
            bytes += o.len;
            todo.push(o.clone());
        }
    }
    CURSOR.lock().unwrap_or_else(|e| e.into_inner()).0 = next;
    for o in todo {
        let before = o.events.load(Relaxed);
        let Some((at, Some(kept))) = *o.check.lock().unwrap_or_else(|e| e.into_inner()) else {
            continue;
        };
        if at != before || o.lock_open() {
            continue;
        }
        let now = read(&o);
        add(CHECKS, 1);
        // The lock state read again after hashing.
        if o.events.load(Relaxed) != before || o.lock_open() || !o.in_class() {
            continue;
        }
        match now {
            Some(now) if now != kept => changed(&o),
            _ => {}
        }
    }
}

/// `object`'s title bytes changed with no event: counted, said once
/// per creation chain.
fn changed(object: &Object) {
    add(CHANGED, 1);
    static SAID: Mutex<Vec<[u64; crate::writers::DEPTH]>> = Mutex::new(Vec::new());
    let first = {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        let first = !said.contains(&object.chain);
        if first {
            said.push(object.chain);
        }
        first
    };
    // Taken again: what it holds now is the next judge.
    now(object);
    if first {
        tracing::warn!(
            address = format_args!("{:#x}", object.start),
            size = object.len,
            bind = format_args!("{:#x}", object.bind),
            mem_flags = format_args!("{:#x}", object.mem_flags),
            heap = ?object.heap,
            created_by = crate::writers::chain_text(&object.chain),
            "buffer objects: an object's title bytes changed with no event of the title's (a write with no lock; \
                 said once per creation chain; counted)"
        );
    }
}

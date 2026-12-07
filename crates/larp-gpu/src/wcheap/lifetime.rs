#[allow(unused_imports)]
use super::*;

/// A title lock (`rage_tex_lock`: ptr +0, size +0x18, resource +0x30,
/// mode +0x3C) as it is at a call.
#[derive(Clone, Copy, Debug)]
pub struct Lock {
    pub ptr: usize,
    pub size: usize,
    /// 1 read, 2 write, 3 read-write, 4 discard, 5 no-overwrite.
    pub mode: u8,
    /// `None` for a null resource.
    pub resource: Option<Resource>,
}

/// A write lock seen open, by its pointer.
pub(super) struct Open {
    pub(super) end: usize,
    /// Locks opened on the range and not yet unlocked.
    pub(super) openers: u32,
}

pub(super) static OPEN: Mutex<BTreeMap<usize, Open>> = Mutex::new(BTreeMap::new());

pub(super) fn open() -> std::sync::MutexGuard<'static, BTreeMap<usize, Open>> {
    OPEN.lock().unwrap_or_else(|e| e.into_inner())
}

/// `tex_lock` returned true for `lock`: a lock that may write (any mode
/// but read) over the heap ends what is final there before the title has
/// its pointer, and is noted open.
pub fn locked(lock: Lock) {
    if lock.ptr == 0 || lock.size == 0 {
        return;
    }
    // A readback object: a read lock finds the newest copy landed, counted
    // by what that is (`crate::copyback::readbacks`).
    if let Some(rb) = lock.resource.and_then(|r| crate::copyback::readbacks::at(r.memory)) {
        crate::copyback::readbacks::locked(&rb, lock.mode == 1);
        return;
    }
    // A buffer object of `crate::bufobj`: a read lock takes it out of the
    // class (the CPU reads GPU output there); a write lock is noted open on
    // it. Nothing is final in it.
    if let Some(object) = lock_object(&lock) {
        if lock.mode == 1 {
            object.leave(crate::bufobj::Leave::ReadLock);
        } else {
            crate::bufobj::lock_opened(&object);
        }
        return;
    }
    // A read lock on a buffer the GPU owns: the title reads GPU output
    // there, which title memory does not hold (must be 0).
    if lock.mode == 1 {
        if let Some(resource) = lock.resource
            && is_taken(&resource)
        {
            if READ_LOCKS_TAKEN.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(
                    memory = format_args!("{:#x}", resource.memory),
                    len = resource.len,
                    bind = format_args!("{:#x}", resource.bind),
                    "a read lock on a buffer the GPU owns: the title reads GPU output that \
                     title memory does not hold (said once; counted)"
                );
            }
        }
        return;
    }
    let Some(end) = lock.ptr.checked_add(lock.size) else { return };
    if !crate::regions::meets_wc_heap(lock.ptr, lock.size) {
        return;
    }
    crate::finals::end(lock.ptr, end, Ended::LockOpened);
    #[cfg(feature = "diagnostics")]
    {
        counts::add(counts::LOCKS, 1);
        forget_ended(lock.ptr, end);
    }
    if registry_on()
        && let Some(resource) = lock.resource
        && let Some(b) = registry().get_mut(&resource.memory)
    {
        b.write_locks += 1;
        #[cfg(feature = "diagnostics")]
        if b.taken {
            counts::add(counts::TAKEN_LOCKS, 1);
        }
    }
    let mut open = open();
    let entry = open.entry(lock.ptr).or_insert(Open { end, openers: 0 });
    entry.end = entry.end.max(end);
    entry.openers += 1;
}

/// The buffer object of `crate::bufobj`'s class that `lock` is on: the
/// object at the lock's resource's memory, else the one holding its
/// pointer.
pub(super) fn lock_object(lock: &Lock) -> Option<std::sync::Arc<crate::bufobj::Object>> {
    let object = lock
        .resource
        .and_then(|resource| crate::bufobj::at(resource.memory))
        .or_else(|| crate::bufobj::holding(lock.ptr))?;
    object.in_class().then_some(object)
}

/// Why an unlock in the heap made nothing final (diagnostics).
#[derive(Clone, Copy)]
#[repr(u8)]
pub(super) enum NotFinal {
    /// No lock was seen open at its pointer (a lock that failed).
    NoLock,
    /// Another lock on the range is still open.
    StillOpen,
    /// Not a write lock (mode other than 2).
    NotWrite,
    /// A texture.
    Texture,
    /// Not memory the buffer owns from this heap, or the range lies
    /// outside the buffer or the heap.
    NotOwned,
}

#[cfg(feature = "diagnostics")]
pub(super) const NOT_FINALS: usize = 5;

/// `tex_unlock(lock)` is about to run: the end of a write window. The
/// locked part of the buffer becomes final with a new generation if
/// nothing says otherwise ([`NotFinal`]).
pub fn unlocking(lock: Lock) {
    if lock.ptr == 0 || lock.size == 0 {
        return;
    }
    // A readback object: a CPU write found at the close goes up whole.
    if let Some(rb) = lock.resource.and_then(|r| crate::copyback::readbacks::at(r.memory)) {
        crate::copyback::readbacks::closing(&rb);
        return;
    }
    // A buffer object of `crate::bufobj`: the whole object goes up from
    // title memory, whether the lock's opening was seen or not; before its
    // first use nothing does.
    if lock.mode != 1
        && let Some(object) = lock_object(&lock)
    {
        crate::bufobj::lock_closing(&object);
        let how = crate::shadow::object_written(&object);
        crate::bufobj::closed(&object, how);
        return;
    }
    let Some(resource) = lock.resource else { return };
    if !crate::regions::meets_wc_heap(lock.ptr, lock.size) {
        return;
    }
    let seen = {
        let mut open = open();
        match open.get_mut(&lock.ptr) {
            None => None,
            Some(entry) => {
                entry.openers -= 1;
                let last = entry.openers == 0;
                if last {
                    open.remove(&lock.ptr);
                }
                Some(last)
            }
        }
    };
    // A taken buffer: no final range; the whole buffer goes up from title
    // memory to its copy ahead of the next submission.
    if seen.is_some() && lock.mode != 1 && is_taken(&resource) {
        let now = crate::shadow::taken_written(resource.memory as u64);
        if registry_on()
            && let Some(b) = registry().get_mut(&resource.memory)
        {
            b.lock_uploads += 1;
        }
        // The member's bytes as the close leaves them (diagnostics).
        #[cfg(feature = "diagnostics")]
        check::now(resource.memory);
        #[cfg(feature = "diagnostics")]
        counts::add(if now.is_some() { counts::TAKEN_UNLOCKS } else { counts::TAKEN_UNLOCKS_LOST }, 1);
        #[cfg(not(feature = "diagnostics"))]
        let _ = now;
        return;
    }
    let (start, end) = (
        lock.ptr.max(resource.memory),
        lock.ptr.saturating_add(lock.size).min(resource.memory.saturating_add(resource.len)),
    );
    let why = match seen {
        None => Some(NotFinal::NoLock),
        Some(false) => Some(NotFinal::StillOpen),
        _ if lock.mode != 2 => Some(NotFinal::NotWrite),
        _ if resource.texture() => Some(NotFinal::Texture),
        _ if !resource.owned_here() || start >= end || !crate::regions::in_wc_heap(start, end - start) => {
            Some(NotFinal::NotOwned)
        }
        _ => None,
    };
    match why {
        Some(why) => {
            #[cfg(feature = "diagnostics")]
            counts::add(counts::NOT_FINAL + why as usize, 1);
            #[cfg(not(feature = "diagnostics"))]
            let _ = why;
        }
        None => {
            crate::finals::make(Class::WcHeap, start, end, resource.memory, "an unlock");
            #[cfg(feature = "diagnostics")]
            {
                counts::add(counts::UNLOCK_FINAL, 1);
                counts::add(counts::UNLOCK_FINAL_BYTES, (end - start) as u64);
                forget_ended(start, end);
            }
        }
    }
}

/// `gbuf_create_resource` returned true for `resource`, having allocated
/// its memory; `initial_data`: it copied initial data in. With it the
/// buffer is final with a new generation; without, what is final there
/// ends (a fresh allocation: a final range there was another buffer's,
/// which [`released`] should have ended).
pub fn created(resource: Resource, initial_data: bool) {
    // A buffer object of `crate::bufobj`: no final range is made for it.
    let uploaded = object_created(&resource);
    let mine = stale_takes(&resource);
    if resource.memory == 0 || resource.len == 0 || !resource.owned_here() {
        return;
    }
    let Some(end) = resource.memory.checked_add(resource.len) else { return };
    if !crate::regions::in_wc_heap(resource.memory, resource.len) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    forget_ended(resource.memory, end);
    let taken = mine.is_some() && crate::regions::in_taken(resource.memory, resource.len);
    let ring = CREATING.with(Cell::get).is_some_and(|c| c.ring);
    if registry_on() {
        let mut map = registry();
        let gone: Vec<usize> = meeting(&map, resource.memory, end).map(|(m, _)| m).collect();
        for m in gone {
            map.remove(&m);
        }
        map.insert(
            resource.memory,
            Buf {
                len: resource.len,
                bind: resource.bind,
                initial_data,
                write_locks: 0,
                taken,
                lock_uploads: 0,
                ring,
                #[cfg(feature = "diagnostics")]
                chain: crate::writers::title_chain(),
                #[cfg(feature = "diagnostics")]
                check: None,
            },
        );
        ANY_BUFFER.store(true, Relaxed);
    }
    // A taken ring member's bytes as its creation leaves them (diagnostics).
    #[cfg(feature = "diagnostics")]
    if taken && ring {
        check::now(resource.memory);
    }
    // A taken buffer and a buffer object have no final range: nothing
    // refreshes their copies.
    if taken || uploaded {
        crate::finals::end(resource.memory, end, Ended::Allocated);
        return;
    }
    if initial_data {
        crate::finals::make(Class::WcHeap, resource.memory, end, resource.memory, "a creation with initial data");
        #[cfg(feature = "diagnostics")]
        {
            counts::add(counts::CREATE_FINAL, 1);
            counts::add(counts::CREATE_FINAL_BYTES, resource.len as u64);
        }
    } else {
        crate::finals::end(resource.memory, end, Ended::Allocated);
        #[cfg(feature = "diagnostics")]
        counts::add(counts::CREATE_PLAIN, 1);
    }
}

/// `gbuf_release_parts` is about to give the buffer memory at `memory`
/// (cpu_kind `cpu_kind`) back to its heap: the buffer's final ranges end.
pub fn released(memory: usize, cpu_kind: u8) {
    if memory == 0 {
        return;
    }
    // A buffer object of `crate::bufobj` (either heap, in the class or
    // not): its entry goes, however it was registered.
    if let Some(object) = crate::bufobj::released(memory) {
        crate::shadow::let_go_object(&object);
    }
    #[cfg(feature = "diagnostics")]
    crate::bufobj::seen::gone(memory, false);
    // A readback object (either heap): no longer the GPU's.
    if crate::copyback::readbacks::released(memory) {
        crate::regions::untake(memory);
        crate::shadow::let_go_taken(memory as u64);
        if registry_on() {
            registry().remove(&memory);
        }
        return;
    }
    if cpu_kind > 1 {
        return;
    }
    if crate::regions::untake(memory) {
        crate::shadow::let_go_taken(memory as u64);
        #[cfg(feature = "diagnostics")]
        counts::add(counts::TAKEN_RELEASED, 1);
    }
    if registry_on() {
        registry().remove(&memory);
    }
    #[cfg(feature = "diagnostics")]
    {
        counts::add(counts::RELEASES, 1);
        let mut ended = ended_notes();
        let gone: Vec<usize> =
            ended.range(memory..).take_while(|(_, v)| v.1 == memory).map(|(&s, _)| s).collect();
        for s in gone {
            ended.remove(&s);
        }
    }
    crate::finals::end_origin(Class::WcHeap, memory, Ended::BufferReleased);
}

/// At the return of a creation that allocated `resource`'s memory (mem_flags
/// bit 2: `gbuf_create_resource` sets it only when it allocates),
/// in either heap: the take this
/// creation made, if any ([`registering`]), returned. Takes exist only in
/// the write-combined heap (taken buffers, readback objects) and the
/// coherent heap (readback objects), and the title allocates a buffer's
/// memory only from memory no live buffer holds; so another take still
/// standing over memory just allocated is one whose release was not seen:
/// the title has handed its memory out again, and it is given back
/// (counted; must not happen). A creation that did not allocate may lie
/// over a take rightly (its memory is the caller's), and is left alone.
pub(super) fn stale_takes(resource: &Resource) -> Option<usize> {
    let mine = CREATING.with(Cell::get).and_then(|c| c.registered).filter(|r| r.2).map(|r| r.0);
    if resource.memory == 0 || resource.len == 0 || resource.mem_flags & 4 == 0 {
        return mine;
    }
    for start in crate::regions::taken_meeting(resource.memory, resource.len) {
        if Some(start) == mine {
            continue;
        }
        // A readback object's entry goes with its take, as at its release.
        crate::copyback::readbacks::released(start);
        crate::regions::untake(start);
        crate::shadow::let_go_taken(start as u64);
        if STALE_TAKES.fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                taken = format_args!("{start:#x}"),
                memory = format_args!("{:#x}", resource.memory),
                len = resource.len,
                bind = format_args!("{:#x}", resource.bind),
                "a buffer was created over a buffer the GPU owns whose release was not seen: the old one is given \
                 back (said once; counted)"
            );
        }
    }
    mine
}

/// Diagnostics: the heap's final ranges a write of ours ended, by start:
/// (end, the buffer's memory), until an event or a lock over them.
#[cfg(feature = "diagnostics")]
pub(super) static ENDED: Mutex<BTreeMap<usize, (usize, usize)>> = Mutex::new(BTreeMap::new());

#[cfg(feature = "diagnostics")]
pub(super) fn ended_notes() -> std::sync::MutexGuard<'static, BTreeMap<usize, (usize, usize)>> {
    ENDED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Diagnostics: a write of ours ended `f` (`crate::finals`).
#[cfg(feature = "diagnostics")]
pub(crate) fn ended_by_us(f: &crate::finals::Final) {
    ended_notes().insert(f.start, (f.end, f.origin));
}

/// Diagnostics: notes of ended ranges sharing a byte with `[from, to)`
/// are gone (an event or a lock there).
#[cfg(feature = "diagnostics")]
pub(super) fn forget_ended(from: usize, to: usize) {
    let mut ended = ended_notes();
    let gone: Vec<usize> = ended.range(..to).rev().take_while(|(_, v)| v.0 > from).map(|(&s, _)| s).collect();
    for s in gone {
        ended.remove(&s);
    }
}

/// Diagnostics: the bytes of `[from, to)` inside the ranges of `map`
/// (by start, apart; `end_of` gives each one's end).
#[cfg(feature = "diagnostics")]
pub(super) fn inside<V>(map: &BTreeMap<usize, V>, from: usize, to: usize, end_of: impl Fn(&V) -> usize) -> usize {
    map.range(..to)
        .rev()
        .take_while(|(_, v)| end_of(*v) > from)
        .map(|(&s, v)| end_of(v).min(to) - s.max(from))
        .sum()
}

/// Diagnostics (`crate::askwhy`): per piece of `pieces` (in order, apart,
/// in the heap), its bytes in final ranges of the heap, inside an open
/// lock, and ended by a write of ours since their event. Each lock is
/// taken once for all of them.
#[cfg(feature = "diagnostics")]
pub(crate) fn states(pieces: &[(usize, usize)]) -> Vec<[usize; 3]> {
    let (Some(&(from, _)), Some(&(_, to))) = (pieces.first(), pieces.last()) else {
        return Vec::new();
    };
    let finals: Vec<(usize, usize)> = crate::finals::meeting(from, to)
        .iter()
        .filter(|f| f.class == Class::WcHeap)
        .map(|f| (f.start, f.end))
        .collect();
    let finals: BTreeMap<usize, usize> = finals.into_iter().collect();
    let open = open();
    let ended = ended_notes();
    pieces
        .iter()
        .map(|&(a, b)| [inside(&finals, a, b, |&e| e), inside(&open, a, b, |v| v.end), inside(&ended, a, b, |v| v.0)])
        .collect()
}

/// Diagnostics: a refresh of a host copy over `gaps` (where no shader
/// writes, in order): its bytes in the heap are counted by class (final
/// and held by the copy, final and not held, inside an open lock, ended by
/// a write of ours since their event, never had an event).
#[cfg(feature = "diagnostics")]
pub(crate) fn refresh(held: &crate::finals::Held, gaps: &[(usize, usize)]) {
    use counts::*;
    let mut bytes = [0usize; 5];
    let mut by_holder = [[0usize; 3]; HOLDERS];
    let mut met = false;
    for &(from, to) in gaps {
        for (a, b) in crate::regions::wc_heap_parts(from, to) {
            met = true;
            let mut at = a;
            let mut plain: Vec<(usize, usize)> = Vec::new();
            for f in crate::finals::meeting(a, b) {
                let (x, y) = (f.start.max(a), f.end.min(b));
                if at < x {
                    plain.push((at, x));
                }
                if f.class == Class::WcHeap {
                    let held = held.holds(&f, x, y);
                    bytes[0] += held;
                    bytes[1] += (y - x) - held;
                } else {
                    plain.push((x, y));
                }
                at = y;
            }
            if at < b {
                plain.push((at, b));
            }
            let parts: Vec<(usize, usize, Holder)> = plain.iter().flat_map(|&(x, y)| holders(x, y)).collect();
            let open = open();
            let ended = ended_notes();
            for (x, y, holder) in parts {
                let o = inside(&open, x, y, |v| v.end);
                let e = inside(&ended, x, y, |v| v.0);
                let n = (y - x).saturating_sub(o + e);
                bytes[2] += o;
                bytes[3] += e;
                bytes[4] += n;
                for (i, v) in [o, e, n].into_iter().enumerate() {
                    by_holder[holder as usize][i] += v;
                }
            }
        }
    }
    if !met {
        return;
    }
    add(REFRESHES, 1);
    for (i, &n) in bytes.iter().enumerate() {
        add(REFRESH_BYTES + i, n as u64);
    }
    let total: usize = bytes.iter().sum();
    if total > 0 && bytes[0] == total {
        add(REFRESHES_HELD, 1);
    }
    if bytes[2] > 0 {
        add(REFRESHES_OPEN, 1);
    }
    if total > 0 && bytes[4] == total {
        add(REFRESHES_NEVER, 1);
    }
    for (h, asked) in by_holder.iter().enumerate() {
        for (i, &n) in asked.iter().enumerate() {
            add(HOLDER_BYTES + 3 * h + i, n as u64);
        }
        if asked.iter().any(|&n| n > 0) {
            add(HOLDER_REFRESHES + h, 1);
        }
    }
}

/// What a byte of the heap a refresh asked about lies in (diagnostics), by
/// the registry of the heap's buffers.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
#[repr(u8)]
pub(super) enum Holder {
    /// A ring member with a GPU-write bind (left to title memory: the
    /// taken ones are never refreshed).
    GpuWriteRing = 0,
    /// Another ring member.
    Ring = 1,
    /// A buffer that is no ring member.
    Buffer = 2,
    /// No buffer the creation hook saw.
    Nothing = 3,
}

#[cfg(feature = "diagnostics")]
pub(super) const HOLDERS: usize = 4;

/// Diagnostics: `[from, to)` split by what its bytes lie in.
#[cfg(feature = "diagnostics")]
pub(super) fn holders(from: usize, to: usize) -> Vec<(usize, usize, Holder)> {
    let map = registry();
    let mut out = Vec::new();
    let mut at = from;
    for (m, b) in meeting(&map, from, to) {
        let (x, y) = (m.max(from), (m + b.len).min(to));
        if at < x {
            out.push((at, x, Holder::Nothing));
        }
        let holder = match (b.ring, take_bind(b.bind)) {
            (true, true) => Holder::GpuWriteRing,
            (true, false) => Holder::Ring,
            _ => Holder::Buffer,
        };
        out.push((x, y, holder));
        at = y;
    }
    if at < to {
        out.push((at, to, Holder::Nothing));
    }
    out
}

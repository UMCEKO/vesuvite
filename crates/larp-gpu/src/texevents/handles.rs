#[allow(unused_imports)]
use super::*;

/// The title gave the placed chunk `[start, start + len)` (window-B
/// address) back to the pager (`crate::streamed::released`).
pub(crate) fn released(start: usize, len: usize) {
    let _ = release(start as u64, len as u64, RELEASES);
}

/// GPU memory `[at, at + len)` of the streaming allocator's arena went
/// back (`crate::pager`: a release of GPU chunks, or the mip code's unmap).
/// Called with the allocator's lock held: this takes the lock of the
/// staged views' entries, then two locks of its own, and calls nothing
/// else.
pub fn unmapped(at: usize, len: usize) {
    let _ = release(at as u64, len as u64, UNMAPS);
}

/// The title is giving the view slot at `handle` back to its pool of
/// single views (`crate::descriptor` `view_slot_freeing`, before the free):
/// it is no texture's slot from here on. The pool gives out the slot freed
/// last, with no frame count, so
/// the record written there next is as a rule another texture's, and while
/// the title streams often one of the same description: compared with what
/// the slot showed ([`same_texture`], [`same_but_place`]) it would pass for
/// that texture at another residency. So the slot shows nothing of the
/// registry from here on, its record is no longer its own, and a hold of it
/// ([`hold`]) is over.
///
/// The title waits for no GPU work at the free itself: a streamed
/// resource's slots go once the streamer's keep-alive has run out, the
/// frames that drew it finished; a material's parameter change and the mip
/// record3 release free one with frames in flight, whose lists pick the
/// slot by an index in their data, some of them recorded after the free.
/// The console's slot names the old memory
/// for them until it is written again. So a slot that showed a texture of
/// the registry, or a released one, keeps showing it ([`freed_held`]) while
/// `crate::slotfree` keeps the slot from the title's pool, which it does
/// until those lists have run; it ends the hold just before it gives the
/// slot back ([`slot_returning`]). Where `desc_view_pool_free` is not
/// detoured this is never called.
pub(crate) fn slot_freed(handle: u64) {
    let began = crate::host::started();
    let frame = crate::frame::current();
    let showed = registry().slot_freed(handle, began, frame);
    if showed {
        add(FREED_SHOWING, 1);
    }
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_OTHER_VIEW);
        add(FREED_HELD, 1);
    }
}

/// `crate::slotfree` is about to give the slot at `handle` back to the
/// title's pool: the lists that may pick it by an index from before the
/// free have run. A hold of it ([`slot_freed`]) ends, and its host slot is
/// made from its record, which names no view (null), before the texture it
/// showed is let go. After the push the pool may give the slot to a view on
/// any thread, whose making finds no hold and is made as from nothing.
pub(crate) fn slot_returning(handle: u64) {
    if FREED_COUNT.load(Relaxed) == 0 {
        return;
    }
    let Some(f) = freed().remove(&handle) else { return };
    FREED_COUNT.fetch_sub(1, Relaxed);
    add(FREED_ENDED, 1);
    #[cfg(feature = "diagnostics")]
    {
        let subs = crate::host::started().saturating_sub(f.began);
        let frames = crate::frame::current().saturating_sub(f.frame);
        add(FREED_SUBMISSIONS, subs);
        add(FREED_FRAMES, frames);
        FREED_MOST[0].fetch_max(subs, Relaxed);
        FREED_MOST[1].fetch_max(frames, Relaxed);
    }
    crate::descriptor::mirror_now(handle);
    drop(f);
}

/// A title slot the title freed ([`slot_freed`]) while it showed a texture
/// of the registry or a released one: its host slot keeps showing that
/// texture ([`freed_held`]) until `crate::slotfree` gives the slot back to
/// the title's pool ([`slot_returning`]).
pub(super) struct Freed {
    /// Submissions started and the frame at the free.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) began: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) frame: u64,
    /// The texture the slot shows, kept alive while it does.
    #[allow(dead_code)]
    pub(super) showed: Arc<Hosted>,
}

/// By title slot. Lock order: the registry's lock, and [`HELD`]'s and
/// [`LINGER`]'s, before this one; none of the layer's is taken under it.
pub(super) static FREED: Mutex<BTreeMap<u64, Freed>> = Mutex::new(BTreeMap::new());
/// How many [`FREED`] has: with none, a making does not take its lock.
pub(super) static FREED_COUNT: AtomicU64 = AtomicU64::new(0);
/// Diagnostics, since the last line: the most submissions and frames a
/// freed slot was held for.
#[cfg(feature = "diagnostics")]
pub(super) static FREED_MOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(super) fn freed() -> std::sync::MutexGuard<'static, BTreeMap<u64, Freed>> {
    FREED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the host slot of the title slot at `handle` keeps showing what
/// it showed when the title freed the slot ([`slot_freed`]), instead of
/// being made from the record there now, naming `view` (none: no view, as
/// after the free). Asked by every making that would change the slot,
/// before anything else is judged.
///
/// While the hold stands `crate::slotfree` keeps the slot from the title's
/// pool, so the record names no view and the slot is kept: lists that pick
/// it by an index from before the free may still run, and the console's
/// slot names the old memory for them. A view there would be the title's
/// write into a slot it freed (counted, must be 0): the hold ends and the
/// slot is made from it, as the console's slot shows it from the write on.
pub(crate) fn freed_held(handle: u64, view: Option<&View>, for_draw: bool) -> bool {
    if FREED_COUNT.load(Relaxed) == 0 {
        return false;
    }
    let mut all = freed();
    if !all.contains_key(&handle) {
        return false;
    }
    if view.is_some() {
        all.remove(&handle);
        FREED_COUNT.fetch_sub(1, Relaxed);
        add(FREED_WRITTEN, 1);
        return false;
    }
    if for_draw {
        add(FREED_BINDS, 1);
    }
    true
}

/// The mip handle `handle` was released (`crate::mips::release`): its
/// entry leaves, and the slots showing its texture show a released texture
/// from here on ([`linger`]).
pub(crate) fn handle_released(handle: u64) {
    let _ = release(handle, 1, HANDLE_RELEASES);
}

/// The mip handle `handle` (`crate::mips`) shows `hosted`, of `shape`, of
/// description `key` from title level `first` on, from now on (its
/// exchange, queued behind the texture's copies under the ops queue's
/// lock). `hosted` may be the entry of other handles already, or one that
/// left the registry and is kept (`crate::mips`, the kept textures): it is
/// in the registry again.
///
/// What a making finds at the handle ([`find`], [`hold`]) is the entry's
/// texture. A storage worker exchanges at any time, a drain's among them:
/// after the drain took the queued ops (`Host::mips_send`) the new
/// texture's copies go ahead of the next submission's lists, not this one's,
/// and a slot this drain made of it (a record the events wrote, a slot made
/// again, a due flip) would be read by this submission's lists unfilled and
/// in the copy state, with no hold if it showed nothing or another texture.
/// So a texture no drain has sent ([`Hosted::set_sent`]) does not replace
/// the entry: it waits behind it ([`Registry`]'s `waiting`), and makings go
/// on showing the entry's texture, whose copies are ahead of every list
/// sent from here on, until the drain that sends the new texture's copies
/// makes it the entry ([`handle_sent`]) and then the slots that show the
/// handle again ([`slots_showing`]) under [`hold`], which keeps each on the
/// old texture until the new one's copy runs before every list that can
/// read it. A making on a bind or a copy shows the older texture too: the
/// slot it writes is read by every list that names it, those of a
/// submission in its drain among them.
///
/// A texture already sent (a kept one drained before) replaces the entry
/// at once, and those waiting before it are passed over; so does any
/// texture at a handle with no entry yet (its first: no older texture to
/// show; the records written before it are its creation view, null).
/// Either way a staged view of the handle is made again at its next use.
pub(crate) fn handle_shows(handle: u64, key: [u32; 14], first: u32, shape: Arc<Shape>, hosted: Arc<Hosted>) {
    let serial = SERIAL.fetch_add(1, Relaxed);
    let frame = crate::frame::current();
    let replaced = {
        let mut shard = registry().addr_bucket(handle).lock.write().unwrap_or_else(|e| e.into_inner());
        let waits = hosted.sent.load(Relaxed) == 0 && shard.entries.contains_key(&handle);
        hosted.enter();
        let entry = Entry {
            key,
            first,
            serial,
            kind: LEVELS,
            shape,
            hosted,
            hash: None,
            frame,
            #[cfg(feature = "diagnostics")]
            chain: Default::default(),
        };
        if waits {
            shard.waiting.entry(handle).or_default().push(entry);
            add(HANDLE_WAITED, 1);
            false
        } else {
            if let Some(old) = shard.insert_entry(handle, entry) {
                old.hosted.leave();
            }
            if let Some(passed) = shard.waiting.remove(&handle) {
                add(HANDLE_PASSED, passed.len() as u64);
                for e in passed {
                    e.hosted.leave();
                }
            }
            true
        }
    };
    if replaced {
        told(handle);
    }
}

/// A drain sent `hosted`'s copies ahead of its submission's lists
/// (`Host::mips_send`, after [`Hosted::set_sent`] and before it makes the
/// slots showing `handle` again): if it waits behind the handle's entry
/// ([`handle_shows`]), it is the entry from now on, and those that waited
/// before it, exchanged earlier and never shown, are passed over. One
/// that waits behind it stays, for the drain that sends it.
pub(crate) fn handle_sent(handle: u64, hosted: &Arc<Hosted>) {
    {
        let mut shard = registry().addr_bucket(handle).lock.write().unwrap_or_else(|e| e.into_inner());
        let Some(waiting) = shard.waiting.get_mut(&handle) else { return };
        let Some(at) = waiting.iter().position(|e| Arc::ptr_eq(&e.hosted, hosted)) else { return };
        let mut ahead: Vec<Entry> = waiting.drain(..=at).collect();
        if waiting.is_empty() {
            shard.waiting.remove(&handle);
        }
        let Some(entry) = ahead.pop() else { return };
        add(HANDLE_PASSED, ahead.len() as u64);
        for e in ahead {
            e.hosted.leave();
        }
        let Some(shown) = shard.entries.get_mut(&handle) else {
            entry.hosted.leave();
            return;
        };
        std::mem::replace(shown, entry).hosted.leave();
        add(HANDLE_SENT, 1);
    }
    told(handle);
}

/// The title slots whose host slot shows a texture of the entry at
/// `address` (a mip handle's, `crate::mips`).
pub(crate) fn slots_showing(address: u64) -> Vec<u64> {
    registry().slots_showing(address)
}

/// `len` bytes of the upload memory the registry's copies are cut from: the
/// buffer, the offset in it, where the CPU writes them (`crate::mips`).
pub(crate) fn upload_memory(len: u64) -> Option<(HostBuffer, u64, *mut u8)> {
    upload_then(len, |_| true, |_, cut| cut)
}

/// The memory `[start, start + len)` holds no texture any more: the entries
/// starting there leave the registry, their queued uploads are dropped,
/// and the slots showing textures of the range show released textures from
/// here on ([`linger`], from the next drain). The entries removed.
pub(super) fn release(start: u64, len: u64, why: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    add(why, 1);
    let end = start.saturating_add(len);
    crate::descriptor::stage::left(start, end);
    let reg = registry();
    let mut removed = 0u64;
    let evict = |s: usize| {
        let gone = reg.evict_shard(s, start, end, |unbind, has_queued| {
            if !unbind.is_empty() || has_queued {
                with_queue(|q| {
                    let mut freed = 0;
                    for p in q.uploads.iter().filter(|p| (start..end).contains(&p.late.address) && addr_shard_idx(p.late.address) == s) {
                        let mut state = p.late.state();
                        match std::mem::replace(&mut *state, Bytes::Dropped) {
                            Bytes::Dropped => continue,
                            Bytes::Read(_, bytes, _) => freed += bytes,
                            Bytes::Waiting | Bytes::Reading => {}
                        }
                        drop(state);
                        p.late.settled.notify_all();
                        add(DROPPED, 1);
                    }
                    q.bytes = q.bytes.saturating_sub(freed);
                    q.unbind.extend(unbind);
                });
            }
        });
        for &a in &gone {
            told(a);
        }
        gone.len() as u64
    };
    if len == 1 {
        removed += evict(addr_shard_idx(start));
    } else {
        for s in 0..ADDR_SHARDS {
            removed += evict(s);
        }
    }
    add(REMOVED, removed);
    #[cfg(feature = "diagnostics")]
    if reg.prev_entry_meets(start, end) {
        add(OVERLAP_LEFT, 1);
    }
    removed
}

/// A write of the layer's own into title memory `[at, at + len)`
/// (`crate::watch::writing`): an entry whose range it meets is counted and
/// uploaded again at the next drain. `at` may be the pager's CPU window.
pub(crate) fn ours(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let reg = registry();
    for from in [Some(at), crate::streamed::alias(at)].into_iter().flatten() {
        let (start, end) = (from as u64, (from as u64).saturating_add(len as u64));
        let hit = reg.meeting(start, end);
        for a in hit {
            let bucket = reg.addr_bucket(a);
            let shard = bucket.lock.read().unwrap_or_else(|e| e.into_inner());
            let Some(e) = shard.entries.get(&a) else { continue };
            add(OWN_WRITES, 1);
            #[cfg(feature = "diagnostics")]
            follow(
                OWN_WRITE,
                (a, e.serial),
                None,
                crate::frame::current(),
                format!("write {start:#x}+{:#x}", end - start),
            );
            e.hosted.queued.fetch_add(1, Relaxed);
            let late = Late::new(e.hosted.clone(), e.shape.clone(), a);
            with_queue(|q| {
                q.uploads.push(Pending { late, frame: crate::frame::current() });
                bucket.queued_uploads.fetch_add(1, Ordering::Release);
            });
        }
    }
}

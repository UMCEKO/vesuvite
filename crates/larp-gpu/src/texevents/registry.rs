#[allow(unused_imports)]
use super::*;

/// Events numbered in their order: an entry carries its last event's
/// number, so a doubt about an entry is settled by a later event at its
/// address (a new number there), whatever texture that event made.
pub(super) static SERIAL: AtomicU64 = AtomicU64::new(1);

/// A texture the title placed, by its start address.
pub(super) struct Entry {
    pub(super) key: [u32; 14],
    /// The first level its last event showed.
    pub(super) first: u32,
    /// Its last event's number ([`SERIAL`]) and kind ([`NEW`] and the others).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) serial: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) kind: usize,
    pub(super) shape: Arc<Shape>,
    pub(super) hosted: Arc<Hosted>,
    /// For the check: the hash of the bytes read for its last upload, and
    /// the frame of its last event.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) hash: Option<blake3::Hash>,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) frame: u64,
    /// With the check: the title's return chain of its last event.
    #[cfg(feature = "diagnostics")]
    pub(super) chain: [u64; crate::writers::DEPTH],
}

pub(super) const ADDR_SHARDS: usize = 64;
pub(super) const SLOT_SHARDS: usize = 64;

#[inline]
pub(super) fn addr_shard_idx(address: u64) -> usize {
    let h = (address ^ (address >> 12) ^ (address >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h >> 58) as usize) & (ADDR_SHARDS - 1)
}

#[inline]
pub(super) fn slot_shard_idx(handle: u64) -> usize {
    let h = (handle ^ (handle >> 5) ^ (handle >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h >> 58) as usize) & (SLOT_SHARDS - 1)
}

#[repr(align(64))]
pub(super) struct Padded<T>(pub(super) T);

pub(super) struct SlotState {
    pub(super) shown: Shown,
    pub(super) hosted: Arc<Hosted>,
}

#[derive(Default)]
pub(super) struct SlotShard {
    pub(super) by_handle: crate::host::FastMap<u64, SlotState>,
    pub(super) written: crate::host::FastMap<u64, u64>,
    pub(super) lingering: crate::host::FastMap<u64, (Shown, Arc<Hosted>)>,
}

pub(super) enum AddressSlots {
    One(u64, Arc<Hosted>),
    Many(crate::host::FastMap<u64, Arc<Hosted>>),
}

impl AddressSlots {
    pub(super) fn insert(&mut self, handle: u64, hosted: Arc<Hosted>) {
        match self {
            AddressSlots::One(h, prev) if *h == handle => *prev = hosted,
            AddressSlots::One(h, prev) => {
                let prev_h = *h;
                let prev_hosted = prev.clone();
                let mut map = crate::host::FastMap::default();
                map.reserve(4);
                map.insert(prev_h, prev_hosted);
                map.insert(handle, hosted);
                *self = AddressSlots::Many(map);
            }
            AddressSlots::Many(map) => {
                map.insert(handle, hosted);
            }
        }
    }

    pub(super) fn remove(&mut self, handle: u64) -> bool {
        match self {
            AddressSlots::One(h, _) => *h == handle,
            AddressSlots::Many(map) => {
                map.remove(&handle);
                map.is_empty()
            }
        }
    }

    pub(super) fn handles(&self) -> Vec<u64> {
        match self {
            AddressSlots::One(h, _) => vec![*h],
            AddressSlots::Many(map) => map.keys().copied().collect(),
        }
    }

    pub(super) fn into_each(self, mut f: impl FnMut(u64, Arc<Hosted>)) {
        match self {
            AddressSlots::One(h, hosted) => f(h, hosted),
            AddressSlots::Many(map) => {
                for (h, hosted) in map {
                    f(h, hosted);
                }
            }
        }
    }
}

#[derive(Default)]
pub(super) struct AddrShard {
    pub(super) entries: crate::host::FastMap<u64, Entry>,
    pub(super) ordered_entries: BTreeSet<u64>,
    pub(super) by_address: crate::host::FastMap<u64, AddressSlots>,
    pub(super) ordered_by_address: BTreeSet<u64>,
    pub(super) waiting: crate::host::FastMap<u64, Vec<Entry>>,
}

impl AddrShard {
    pub(super) fn insert_entry(&mut self, address: u64, entry: Entry) -> Option<Entry> {
        self.ordered_entries.insert(address);
        self.entries.insert(address, entry)
    }

    pub(super) fn remove_entry(&mut self, address: u64) {
        if let Some(e) = self.entries.remove(&address) {
            self.ordered_entries.remove(&address);
            e.hosted.leave();
        }
        if !self.waiting.is_empty()
            && let Some(waiting) = self.waiting.remove(&address)
        {
            for e in waiting {
                e.hosted.leave();
            }
        }
    }

    pub(super) fn add_slot(&mut self, address: u64, handle: u64, hosted: Arc<Hosted>) {
        match self.by_address.get_mut(&address) {
            Some(slots) => slots.insert(handle, hosted),
            None => {
                self.ordered_by_address.insert(address);
                self.by_address.insert(address, AddressSlots::One(handle, hosted));
            }
        }
    }

    pub(super) fn remove_slot(&mut self, address: u64, handle: u64) {
        if let Some(slots) = self.by_address.get_mut(&address)
            && slots.remove(handle)
        {
            self.by_address.remove(&address);
            self.ordered_by_address.remove(&address);
        }
    }

    pub(super) fn find(&self, view: &View) -> Found {
        let View::Placed(false, resource, desc) = view else { return Found::none(Miss::Other, None) };
        let address = address(desc);
        if address == 0 {
            return Found::none(Miss::NoMemory, None);
        }
        let key = crate::resource::placed_desc_key(resource);
        let e = match self.entries.get(&address) {
            Some(e) if e.key == key => e,
            Some(_) => return Found::none(Miss::Other, Some(NO_TEXTURE_OTHER)),
            None if crate::mips::is_handle(address) => return Found::none(Miss::Creation, Some(CREATION_NULL)),
            None => return Found::none(Miss::NoEntry, Some(NO_TEXTURE_NONE)),
        };
        let clamped = e.first != crate::resource::first_mip(desc);
        let Ok(mut words) = <[u32; 10]>::try_from(&desc[..10]) else {
            return Found { texture: Err(Miss::Other), miss: None, clamped };
        };
        if e.shape.held > 0 && !from_level(&mut words, e.shape.base, e.shape.held, e.shape.levels) {
            return Found { texture: Err(Miss::Other), miss: Some(NO_TEXTURE_OTHER), clamped };
        }
        Found { texture: Ok((e.hosted.clone(), words)), miss: None, clamped }
    }
}

pub(super) struct AddrBucket {
    pub(super) lock: RwLock<AddrShard>,
    pub(super) queued_uploads: AtomicU32,
}

impl Default for AddrBucket {
    fn default() -> Self {
        Self { lock: RwLock::new(AddrShard::default()), queued_uploads: AtomicU32::new(0) }
    }
}

pub(super) enum TwoAddrGuards<'a> {
    One(std::sync::RwLockWriteGuard<'a, AddrShard>),
    OldFirst(std::sync::RwLockWriteGuard<'a, AddrShard>, std::sync::RwLockWriteGuard<'a, AddrShard>),
    NewFirst(std::sync::RwLockWriteGuard<'a, AddrShard>, std::sync::RwLockWriteGuard<'a, AddrShard>),
}

impl TwoAddrGuards<'_> {
    pub(super) fn split(&mut self) -> (&mut AddrShard, Option<&mut AddrShard>) {
        match self {
            TwoAddrGuards::One(n) => (&mut **n, None),
            TwoAddrGuards::OldFirst(o, n) => (&mut **n, Some(&mut **o)),
            TwoAddrGuards::NewFirst(n, o) => (&mut **n, Some(&mut **o)),
        }
    }
}

pub(super) struct HoldJudged {
    pub(super) new: Arc<Hosted>,
    pub(super) class: usize,
    pub(super) early: Option<bool>,
    pub(super) keep: bool,
    pub(super) diag: MakingSeen,
}

// Lock order: EVENT -> AddrBucket[ascending idx] -> SlotShard -> QUEUE/DOUBTED/HELD/FREED.
pub(super) struct ShardedRegistry {
    pub(super) addrs: Box<[Padded<AddrBucket>]>,
    pub(super) slots: Box<[Padded<RwLock<SlotShard>>]>,
    #[cfg(feature = "diagnostics")]
    pub(super) cursor: Mutex<(usize, u64)>,
}

impl ShardedRegistry {
    pub(super) fn new() -> Self {
        Self {
            addrs: (0..ADDR_SHARDS).map(|_| Padded(AddrBucket::default())).collect::<Vec<_>>().into_boxed_slice(),
            slots: (0..SLOT_SHARDS)
                .map(|_| Padded(RwLock::new(SlotShard::default())))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            #[cfg(feature = "diagnostics")]
            cursor: Mutex::new((0, 0)),
        }
    }

    #[inline]
    pub(super) fn addr_bucket(&self, address: u64) -> &AddrBucket {
        &self.addrs[addr_shard_idx(address)].0
    }

    #[inline]
    pub(super) fn slot_lock(&self, handle: u64) -> &RwLock<SlotShard> {
        &self.slots[slot_shard_idx(handle)].0
    }

    pub(super) fn lock_two_addrs(&self, new_idx: usize, old_idx: Option<usize>) -> TwoAddrGuards<'_> {
        match old_idx {
            None => TwoAddrGuards::One(self.addrs[new_idx].0.lock.write().unwrap_or_else(|e| e.into_inner())),
            Some(o) if o < new_idx => TwoAddrGuards::OldFirst(
                self.addrs[o].0.lock.write().unwrap_or_else(|e| e.into_inner()),
                self.addrs[new_idx].0.lock.write().unwrap_or_else(|e| e.into_inner()),
            ),
            Some(o) => TwoAddrGuards::NewFirst(
                self.addrs[new_idx].0.lock.write().unwrap_or_else(|e| e.into_inner()),
                self.addrs[o].0.lock.write().unwrap_or_else(|e| e.into_inner()),
            ),
        }
    }

    pub(super) fn unplace(&self, address: u64) {
        let mut shard = self.addr_bucket(address).lock.write().unwrap_or_else(|e| e.into_inner());
        shard.remove_entry(address);
        drop(shard);
        crate::descriptor::stage::left(address, address + 1);
    }

    pub(super) fn slot_writing(&self, handle: u64, key: u64) {
        self.slot_lock(handle).write().unwrap_or_else(|e| e.into_inner()).written.insert(handle, key);
    }

    pub(super) fn lookup(&self, view: &View) -> Found {
        let View::Placed(false, _, desc) = view else { return Found::none(Miss::Other, None) };
        let addr = address(desc);
        if addr == 0 {
            return Found::none(Miss::NoMemory, None);
        }
        let shard = self.addr_bucket(addr).lock.read().unwrap_or_else(|e| e.into_inner());
        shard.find(view)
    }

    pub(super) fn slots_showing(&self, address: u64) -> Vec<u64> {
        let shard = self.addr_bucket(address).lock.read().unwrap_or_else(|e| e.into_inner());
        shard.by_address.get(&address).map(AddressSlots::handles).unwrap_or_default()
    }

    pub(super) fn forget_slot(&self, handle: u64) {
        let slot_idx = slot_shard_idx(handle);
        let mut hint_old = {
            let slot_shard = self.slots[slot_idx].0.read().unwrap_or_else(|e| e.into_inner());
            match slot_shard.by_handle.get(&handle) {
                Some(s) => Some(s.shown.address),
                None => {
                    if !slot_shard.lingering.contains_key(&handle) {
                        return;
                    }
                    None
                }
            }
        };
        loop {
            match hint_old {
                None => {
                    let mut slot_shard = self.slots[slot_idx].0.write().unwrap_or_else(|e| e.into_inner());
                    slot_shard.lingering.remove(&handle);
                    match slot_shard.by_handle.get(&handle) {
                        None => return,
                        Some(s) => hint_old = Some(s.shown.address),
                    }
                }
                Some(addr) => {
                    let a_idx = addr_shard_idx(addr);
                    let mut addr_shard = self.addrs[a_idx].0.lock.write().unwrap_or_else(|e| e.into_inner());
                    let mut slot_shard = self.slots[slot_idx].0.write().unwrap_or_else(|e| e.into_inner());
                    slot_shard.lingering.remove(&handle);
                    match slot_shard.by_handle.get(&handle) {
                        None => return,
                        Some(s) if addr_shard_idx(s.shown.address) == a_idx => {
                            let prev = slot_shard.by_handle.remove(&handle).unwrap();
                            addr_shard.remove_slot(prev.shown.address, handle);
                            return;
                        }
                        Some(s) => hint_old = Some(s.shown.address),
                    }
                }
            }
        }
    }

    pub(super) fn slot_freed(&self, handle: u64, began: u64, frame: u64) -> bool {
        let slot_idx = slot_shard_idx(handle);
        let mut hint_old = {
            let slot_shard = self.slots[slot_idx].0.read().unwrap_or_else(|e| e.into_inner());
            slot_shard.by_handle.get(&handle).map(|s| s.shown.address)
        };
        loop {
            let mut addr_guard = hint_old.map(|a| {
                let idx = addr_shard_idx(a);
                (idx, self.addrs[idx].0.lock.write().unwrap_or_else(|e| e.into_inner()))
            });
            let mut slot_shard = self.slots[slot_idx].0.write().unwrap_or_else(|e| e.into_inner());
            if let Some(s) = slot_shard.by_handle.get(&handle) {
                let needed = addr_shard_idx(s.shown.address);
                if addr_guard.as_ref().map(|(i, _)| *i) != Some(needed) {
                    hint_old = Some(s.shown.address);
                    continue;
                }
            }
            slot_shard.written.remove(&handle);
            let lingering = slot_shard.lingering.remove(&handle).map(|(_, hosted)| hosted);
            let shows = slot_shard.by_handle.remove(&handle).map(|s| {
                if let Some((_, addr_shard)) = addr_guard.as_mut() {
                    addr_shard.remove_slot(s.shown.address, handle);
                }
                s.hosted
            });
            if let Some(hosted) = &shows {
                with_queue(|q| q.unbind.push((handle, hosted.clone())));
            }
            let showed = shows.or(lingering);
            if showed.is_some() || FREED_COUNT.load(Relaxed) > 0 {
                let mut freed = freed();
                if freed.contains_key(&handle) {
                    add(FREED_RENEWED, 1);
                } else if let Some(hosted) = &showed {
                    freed.insert(handle, Freed { began, frame, showed: hosted.clone() });
                    FREED_COUNT.fetch_add(1, Relaxed);
                    add(FREED_BEGUN, 1);
                }
            }
            return showed.is_some();
        }
    }

    pub(super) fn judge_hold(&self, handle: u64, key: u64, view: &View) -> (Found, Result<HoldJudged, bool>) {
        let View::Placed(false, resource, desc) = view else {
            return (Found::none(Miss::Other, None), Err(false));
        };
        let addr = address(desc);
        let new_key = crate::resource::placed_desc_key(resource);
        let new_idx = addr_shard_idx(addr);
        let slot_idx = slot_shard_idx(handle);
        let mut hint_old = {
            let addr_shard = self.addrs[new_idx].0.lock.read().unwrap_or_else(|e| e.into_inner());
            let slot_shard = self.slots[slot_idx].0.read().unwrap_or_else(|e| e.into_inner());
            let entry = addr_shard.entries.get(&addr).filter(|e| e.key == new_key);
            let by_handle = slot_shard.by_handle.get(&handle);
            match (entry, by_handle) {
                (None, None) => {
                    let released = slot_shard.lingering.contains_key(&handle);
                    return (addr_shard.find(view), Err(released));
                }
                (Some(e), Some(cur))
                    if Arc::ptr_eq(&cur.hosted, &e.hosted)
                        && cur.shown.address == addr
                        && cur.shown.key == new_key
                        && cur.shown.view.as_slice() == &desc[..10] =>
                {
                    let texture = addr_shard.find(view);
                    if texture.texture.is_ok() {
                        #[cfg(feature = "diagnostics")]
                        if !addr_shard.waiting.is_empty() && addr_shard.waiting.contains_key(&addr) {
                            add(HANDLE_MADE_WAITING, 1);
                        }
                        #[cfg(feature = "diagnostics")]
                        let diag = {
                            let own = slot_shard.written.get(&handle) == Some(&key);
                            MakingSeen {
                                handle,
                                before_sub: copy_before(&e.hosted),
                                moved: None,
                                before: if own { crate::texlevels::BEFORE_OWN } else { crate::texlevels::BEFORE_COPIED },
                                address: addr,
                                first: crate::resource::first_mip(desc),
                                key: new_key,
                                old_address: Some(addr),
                            }
                        };
                        #[cfg(not(feature = "diagnostics"))]
                        let diag = ();
                        return (
                            texture,
                            Ok(HoldJudged { new: e.hosted.clone(), class: SHOWED_SAME, early: None, keep: false, diag }),
                        );
                    }
                    Some(cur.shown.address)
                }
                (_, Some(cur)) => Some(cur.shown.address),
                #[cfg(feature = "diagnostics")]
                (_, None) => slot_shard.lingering.get(&handle).map(|(s, _)| s.address),
                #[cfg(not(feature = "diagnostics"))]
                (_, None) => None,
            }
        };
        loop {
            let old_idx = hint_old.map(addr_shard_idx).filter(|&i| i != new_idx);
            let mut guards = self.lock_two_addrs(new_idx, old_idx);
            let (new_addr, mut old_addr) = guards.split();
            let mut slot_shard = self.slots[slot_idx].0.write().unwrap_or_else(|e| e.into_inner());
            let actual_old = slot_shard.by_handle.get(&handle).map(|s| s.shown.address);
            #[cfg(feature = "diagnostics")]
            let needed_old = actual_old.or_else(|| slot_shard.lingering.get(&handle).map(|(s, _)| s.address));
            #[cfg(not(feature = "diagnostics"))]
            let needed_old = actual_old;
            if let Some(a) = needed_old {
                let a_idx = addr_shard_idx(a);
                if a_idx != new_idx && old_idx != Some(a_idx) {
                    hint_old = Some(a);
                    continue;
                }
            }
            let texture = new_addr.find(view);
            let (showing, released) = match slot_shard.by_handle.get(&handle) {
                Some(s) => (Some((&s.shown, &s.hosted)), false),
                None => (slot_shard.lingering.get(&handle).map(|(s, old)| (s, old)), true),
            };
            let Some(new) = new_addr.entries.get(&addr).filter(|e| e.key == new_key).map(|e| e.hosted.clone()) else {
                let released = released && showing.is_some();
                if !released {
                    slot_shard.lingering.remove(&handle);
                    if let Some(prev) = slot_shard.by_handle.remove(&handle) {
                        if addr_shard_idx(prev.shown.address) == new_idx {
                            new_addr.remove_slot(prev.shown.address, handle);
                        } else if let Some(oa) = old_addr.as_mut() {
                            oa.remove_slot(prev.shown.address, handle);
                        }
                    }
                }
                return (texture, Err(released));
            };
            let own = slot_shard.written.get(&handle) == Some(&key);
            let same_mip_handle = |s: &Shown| s.address == addr && crate::mips::is_handle(addr);
            let class = match showing {
                None => SHOWED_NOTHING,
                Some((_, old)) if Arc::ptr_eq(old, &new) => SHOWED_SAME,
                Some((s, _)) if !own && !same_mip_handle(s) => SHOWED_COPIED,
                Some((s, _)) if same_texture(&s.key, &s.view, &new_key, desc) => {
                    if s.address == addr { SHOWED_IN_PLACE } else { SHOWED_MOVED }
                }
                Some((s, _)) if same_but_place(&s.key, &s.view, &new_key, desc) => {
                    if s.address == addr { SHOWED_IN_PLACE } else { SHOWED_MOVED }
                }
                Some(_) => SHOWED_OTHER,
            };
            if released && showing.is_some() {
                add(LINGER_MADE + usize::from(matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED)), 1);
            }
            #[cfg(feature = "diagnostics")]
            if !new_addr.waiting.is_empty() && new_addr.waiting.contains_key(&addr) {
                add(HANDLE_MADE_WAITING, 1);
            }
            if desc[1] == 8 && matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED) {
                add(VOLUME_SAME, 1);
            }
            #[cfg(feature = "diagnostics")]
            let diag = {
                let shown = showing.map(|(s, _)| s);
                let moved = matches!(class, SHOWED_OTHER | SHOWED_MOVED).then_some(shown).flatten().and_then(|s| {
                    (s.address != addr && same_but_place(&s.key, &s.view, &new_key, desc)).then(|| {
                        let old_entry = if addr_shard_idx(s.address) == new_idx {
                            new_addr.entries.get(&s.address)
                        } else {
                            old_addr.as_deref().and_then(|oa| oa.entries.get(&s.address))
                        };
                        old_entry.is_some_and(|e| showing.is_some_and(|(_, o)| Arc::ptr_eq(o, &e.hosted)))
                    })
                });
                MakingSeen {
                    handle,
                    before_sub: copy_before(&new),
                    moved,
                    before: if own { crate::texlevels::BEFORE_OWN } else { crate::texlevels::BEFORE_COPIED },
                    address: addr,
                    first: crate::resource::first_mip(desc),
                    key: new_key,
                    old_address: shown.map(|s| s.address),
                }
            };
            #[cfg(not(feature = "diagnostics"))]
            let diag = ();
            let early = if class == SHOWED_SAME { None } else { exposure(&new) };
            let keep = early.is_some() && matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED | SHOWED_NOTHING);
            if !keep {
                let mut words = [0; 10];
                words.copy_from_slice(&desc[..10]);
                if class == SHOWED_SAME
                    && texture.texture.is_ok()
                    && let Some(cur) = slot_shard.by_handle.get_mut(&handle)
                    && cur.shown.address == addr
                {
                    cur.shown.key = new_key;
                    cur.shown.view = words;
                } else {
                    slot_shard.lingering.remove(&handle);
                    if let Some(prev) = slot_shard.by_handle.remove(&handle) {
                        if addr_shard_idx(prev.shown.address) == new_idx {
                            new_addr.remove_slot(prev.shown.address, handle);
                        } else if let Some(oa) = old_addr.as_mut() {
                            oa.remove_slot(prev.shown.address, handle);
                        }
                    }
                    if let Ok((hosted, _)) = &texture.texture {
                        let shown = Shown { address: addr, key: new_key, view: words };
                        slot_shard.by_handle.insert(handle, SlotState { shown, hosted: hosted.clone() });
                        new_addr.add_slot(addr, handle, hosted.clone());
                    }
                }
            }
            return (texture, Ok(HoldJudged { new, class, early, keep, diag }));
        }
    }

    pub(super) fn meeting(&self, start: u64, end: u64) -> Vec<u64> {
        let mut best_before: Option<(u64, bool)> = None;
        let mut in_range = Vec::new();
        for bucket in self.addrs.iter() {
            let shard = bucket.0.lock.read().unwrap_or_else(|e| e.into_inner());
            if shard.ordered_entries.is_empty() {
                continue;
            }
            if let Some(&a) = shard.ordered_entries.range(..start).next_back()
                && best_before.is_none_or(|(b, _)| a > b)
            {
                let meets = shard.entries.get(&a).is_some_and(|e| e.shape.meets(a, start, end));
                best_before = Some((a, meets));
            }
            in_range.extend(shard.ordered_entries.range(start..end).copied());
        }
        let mut out = Vec::with_capacity(in_range.len() + 1);
        if let Some((a, true)) = best_before {
            out.push(a);
        }
        out.extend(in_range);
        out
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn prev_entry_meets(&self, start: u64, end: u64) -> bool {
        let mut best: Option<(u64, bool)> = None;
        for bucket in self.addrs.iter() {
            let shard = bucket.0.lock.read().unwrap_or_else(|e| e.into_inner());
            if let Some(&a) = shard.ordered_entries.range(..start).next_back()
                && best.is_none_or(|(b, _)| a > b)
            {
                let meets = shard.entries.get(&a).is_some_and(|e| e.shape.meets(a, start, end));
                best = Some((a, meets));
            }
        }
        best.is_some_and(|(_, meets)| meets)
    }

    pub(super) fn evict_shard(&self, s: usize, start: u64, end: u64, on_locked: impl FnOnce(Vec<(u64, Arc<Hosted>)>, bool)) -> Vec<u64> {
        let bucket = &self.addrs[s].0;
        {
            let shard = bucket.lock.read().unwrap_or_else(|e| e.into_inner());
            let has_entry = !shard.ordered_entries.is_empty() && shard.ordered_entries.range(start..end).next().is_some();
            let has_slot = !shard.ordered_by_address.is_empty() && shard.ordered_by_address.range(start..end).next().is_some();
            if !has_entry && !has_slot && bucket.queued_uploads.load(Ordering::Acquire) == 0 {
                return Vec::new();
            }
        }
        let mut shard = bucket.lock.write().unwrap_or_else(|e| e.into_inner());
        let gone: Vec<u64> = if shard.ordered_entries.is_empty() {
            Vec::new()
        } else {
            shard.ordered_entries.range(start..end).copied().collect()
        };
        for &a in &gone {
            shard.remove_entry(a);
        }
        let addresses: Vec<u64> = if shard.ordered_by_address.is_empty() {
            Vec::new()
        } else {
            shard.ordered_by_address.range(start..end).copied().collect()
        };
        let mut unbind = Vec::new();
        for a in addresses {
            shard.ordered_by_address.remove(&a);
            if let Some(slots) = shard.by_address.remove(&a) {
                slots.into_each(|handle, hosted| {
                    let mut slot_shard = self.slot_lock(handle).write().unwrap_or_else(|e| e.into_inner());
                    if let Some(state) = slot_shard.by_handle.remove(&handle) {
                        slot_shard.lingering.insert(handle, (state.shown, hosted.clone()));
                    }
                    unbind.push((handle, hosted));
                });
            }
        }
        let has_queued = bucket.queued_uploads.load(Ordering::Acquire) > 0;
        on_locked(unbind, has_queued);
        gone
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn counts(&self) -> (usize, usize) {
        let entries = self.addrs.iter().map(|b| b.0.lock.read().unwrap_or_else(|e| e.into_inner()).entries.len()).sum();
        let slots = self.slots.iter().map(|s| s.0.read().unwrap_or_else(|e| e.into_inner()).by_handle.len()).sum();
        (entries, slots)
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn waiting_count(&self) -> usize {
        self.addrs
            .iter()
            .map(|b| b.0.lock.read().unwrap_or_else(|e| e.into_inner()).waiting.values().map(Vec::len).sum::<usize>())
            .sum()
    }
}

pub(super) static REGISTRY: OnceLock<ShardedRegistry> = OnceLock::new();

pub(super) fn registry() -> &'static ShardedRegistry {
    REGISTRY.get_or_init(ShardedRegistry::new)
}

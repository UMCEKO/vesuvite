use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

#[cfg(test)]
mod bench;

const BASE_SHIFT: usize = 6;
const BASE_SIZE: usize = 1 << BASE_SHIFT;
const NUM_BUCKETS: usize = 26;

#[inline]
const fn bucket_capacity(bucket: usize) -> usize {
    BASE_SIZE << bucket
}

#[inline]
fn slot_location(idx: u32) -> (usize, usize) {
    let shifted = u64::from(idx) + BASE_SIZE as u64;
    let msb = (u64::BITS - 1 - shifted.leading_zeros()) as usize;
    let bucket = msb - BASE_SHIFT;
    let offset = (shifted - (1u64 << msb)) as usize;
    (bucket, offset)
}

#[inline]
const fn next_generation(generation: u32) -> u32 {
    let next = generation.wrapping_add(1);
    if next == 0 { 1 } else { next }
}

// Cache-line alignment prevents false sharing between adjacent handle slots on hot paths.
#[repr(align(64))]
struct Slot<T> {
    generation: AtomicU32,
    value: RwLock<Option<T>>,
}

impl<T> Slot<T> {
    fn empty() -> Self {
        Self {
            generation: AtomicU32::new(0),
            value: RwLock::new(None),
        }
    }
}

struct AllocState {
    next_index: u32,
    free: Vec<u32>,
}

#[repr(align(64))]
struct AlignedMutex<T>(Mutex<T>);

pub struct HandleTable<T> {
    chunks: [OnceLock<Box<[Slot<T>]>>; NUM_BUCKETS],
    live: AtomicUsize,
    alloc: AlignedMutex<AllocState>,
}

impl<T> Default for HandleTable<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> HandleTable<T> {
    pub fn new() -> Self {
        Self {
            chunks: [const { OnceLock::new() }; NUM_BUCKETS],
            live: AtomicUsize::new(0),
            alloc: AlignedMutex(Mutex::new(AllocState {
                next_index: 0,
                free: Vec::new(),
            })),
        }
    }

    #[inline]
    fn slot(&self, idx: u32) -> Option<&Slot<T>> {
        let (bucket, offset) = slot_location(idx);
        let chunk = self.chunks.get(bucket)?.get()?;
        chunk.get(offset)
    }

    pub fn insert<H>(&self, make: fn(u32, u32) -> H, val: T) -> H {
        let mut alloc = self.alloc.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(idx) = alloc.free.pop() {
            let slot = self.slot(idx).expect("free list index out of bounds");
            let mut guard = slot.value.write().unwrap_or_else(|e| e.into_inner());
            let generation = slot.generation.load(Ordering::Relaxed);
            debug_assert!(generation != 0);
            debug_assert!(guard.is_none());
            *guard = Some(val);
            self.live.fetch_add(1, Ordering::Relaxed);
            return make(idx, generation);
        }
        let idx = alloc.next_index;
        let (bucket, offset) = slot_location(idx);
        assert!(bucket < NUM_BUCKETS, "handle table overflow");
        let chunk = self.chunks[bucket].get_or_init(|| {
            let cap = bucket_capacity(bucket);
            let mut slots = Vec::with_capacity(cap);
            slots.resize_with(cap, Slot::empty);
            slots.into_boxed_slice()
        });
        let slot = &chunk[offset];
        let mut guard = slot.value.write().unwrap_or_else(|e| e.into_inner());
        *guard = Some(val);
        slot.generation.store(1, Ordering::Release);
        alloc.next_index = idx.checked_add(1).expect("handle table overflow");
        self.live.fetch_add(1, Ordering::Relaxed);
        make(idx, 1)
    }

    pub fn get<H: Copy>(&self, h: H, parts: fn(H) -> (u32, u32)) -> Option<T>
    where
        T: Clone,
    {
        self.with(h, parts, T::clone)
    }

    pub fn with<H: Copy, R>(
        &self,
        h: H,
        parts: fn(H) -> (u32, u32),
        f: impl FnOnce(&T) -> R,
    ) -> Option<R> {
        let (idx, generation) = parts(h);
        if generation == 0 {
            return None;
        }
        let slot = self.slot(idx)?;
        if slot.generation.load(Ordering::Acquire) != generation {
            return None;
        }
        let guard = slot.value.read().unwrap_or_else(|e| e.into_inner());
        // Re-verify generation under the slot lock to prevent ABA after concurrent remove/insert.
        if slot.generation.load(Ordering::Acquire) != generation {
            return None;
        }
        guard.as_ref().map(f)
    }

    pub fn with_mut<H: Copy, R>(
        &self,
        h: H,
        parts: fn(H) -> (u32, u32),
        f: impl FnOnce(&mut T) -> R,
    ) -> Option<R> {
        let (idx, generation) = parts(h);
        if generation == 0 {
            return None;
        }
        let slot = self.slot(idx)?;
        if slot.generation.load(Ordering::Acquire) != generation {
            return None;
        }
        let mut guard = slot.value.write().unwrap_or_else(|e| e.into_inner());
        if slot.generation.load(Ordering::Acquire) != generation {
            return None;
        }
        guard.as_mut().map(f)
    }

    pub fn remove<H: Copy>(&self, h: H, parts: fn(H) -> (u32, u32)) -> Option<T> {
        let (idx, generation) = parts(h);
        if generation == 0 {
            return None;
        }
        let slot = self.slot(idx)?;
        if slot.generation.load(Ordering::Acquire) != generation {
            return None;
        }
        let mut alloc = self.alloc.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut guard = slot.value.write().unwrap_or_else(|e| e.into_inner());
        if slot.generation.load(Ordering::Relaxed) != generation {
            return None;
        }
        let val = guard.take()?;
        slot.generation
            .store(next_generation(generation), Ordering::Release);
        alloc.free.push(idx);
        self.live.fetch_sub(1, Ordering::Relaxed);
        Some(val)
    }

    pub(crate) fn len(&self) -> usize {
        self.live.load(Ordering::Relaxed)
    }

    pub(crate) fn drain_all(&self) -> Vec<T> {
        let mut alloc = self.alloc.0.lock().unwrap_or_else(|e| e.into_inner());
        let limit = alloc.next_index as usize;
        let mut out = Vec::new();
        let mut base = 0usize;
        for chunk_cell in &self.chunks {
            if base >= limit {
                break;
            }
            let Some(chunk) = chunk_cell.get() else {
                break;
            };
            let take = (limit - base).min(chunk.len());
            for (offset, slot) in chunk[..take].iter().enumerate() {
                let mut guard = slot.value.write().unwrap_or_else(|e| e.into_inner());
                if let Some(val) = guard.take() {
                    let generation = slot.generation.load(Ordering::Relaxed);
                    slot.generation
                        .store(next_generation(generation), Ordering::Release);
                    alloc.free.push((base + offset) as u32);
                    out.push(val);
                }
            }
            base += chunk.len();
        }
        self.live.store(0, Ordering::Relaxed);
        out
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;

    use super::{HandleTable, next_generation, slot_location};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct TestHandle(u32, u32);

    fn make_handle(idx: u32, generation: u32) -> TestHandle {
        TestHandle(idx, generation)
    }

    fn handle_parts(h: TestHandle) -> (u32, u32) {
        (h.0, h.1)
    }

    fn pack_handle(h: TestHandle) -> u64 {
        (u64::from(h.1) << 32) | u64::from(h.0)
    }

    fn unpack_handle(raw: u64) -> TestHandle {
        TestHandle(raw as u32, (raw >> 32) as u32)
    }

    #[test]
    fn slot_location_boundaries() {
        assert_eq!(slot_location(0), (0, 0));
        assert_eq!(slot_location(63), (0, 63));
        assert_eq!(slot_location(64), (1, 0));
        assert_eq!(slot_location(191), (1, 127));
        assert_eq!(slot_location(192), (2, 0));
        assert_eq!(slot_location(447), (2, 255));
        assert_eq!(slot_location(448), (3, 0));
        assert_eq!(next_generation(1), 2);
        assert_eq!(next_generation(u32::MAX), 1);
    }

    #[test]
    fn generation_mismatch_after_remove_and_reinsert() {
        let table = HandleTable::new();
        let h1 = table.insert(make_handle, 100u64);
        assert_eq!(h1, TestHandle(0, 1));
        assert_eq!(table.len(), 1);
        assert_eq!(table.get(h1, handle_parts), Some(100));
        assert_eq!(table.with(h1, handle_parts, |v| *v + 1), Some(101));
        assert_eq!(
            table.with_mut(h1, handle_parts, |v| {
                *v += 5;
                *v
            }),
            Some(105)
        );
        assert_eq!(table.remove(h1, handle_parts), Some(105));
        assert_eq!(table.len(), 0);
        assert_eq!(table.get(h1, handle_parts), None);
        assert_eq!(table.with(h1, handle_parts, |v| *v), None);
        assert_eq!(table.with_mut(h1, handle_parts, |v| *v), None);
        assert_eq!(table.remove(h1, handle_parts), None);

        let h2 = table.insert(make_handle, 200u64);
        assert_eq!(h2, TestHandle(0, 2));
        assert_eq!(table.len(), 1);
        assert_eq!(table.get(h1, handle_parts), None);
        assert_eq!(table.with(h1, handle_parts, |v| *v), None);
        assert_eq!(table.with_mut(h1, handle_parts, |v| *v), None);
        assert_eq!(table.remove(h1, handle_parts), None);
        assert_eq!(table.get(h2, handle_parts), Some(200));

        assert_eq!(table.get(TestHandle(0, 0), handle_parts), None);
        assert_eq!(table.get(TestHandle(u32::MAX, 1), handle_parts), None);
        assert_eq!(table.get(TestHandle(10_000, 1), handle_parts), None);
    }

    #[test]
    fn multi_chunk_growth_and_non_clone_values() {
        struct NonClone(u64);

        let table = HandleTable::new();
        let mut handles = Vec::new();
        for i in 0..600u64 {
            handles.push(table.insert(make_handle, NonClone(i * 3)));
        }
        assert_eq!(table.len(), 600);
        for (i, &h) in handles.iter().enumerate() {
            assert_eq!(table.with(h, handle_parts, |v| v.0), Some(i as u64 * 3));
        }
        for (i, &h) in handles.iter().enumerate().step_by(2) {
            let removed = table.remove(h, handle_parts).expect("live slot");
            assert_eq!(removed.0, i as u64 * 3);
            assert!(table.with(h, handle_parts, |v| v.0).is_none());
        }
        assert_eq!(table.len(), 300);
        for i in 0..300u64 {
            let h = table.insert(make_handle, NonClone(10_000 + i));
            assert_eq!(h.1, 2);
            assert_eq!(table.with(h, handle_parts, |v| v.0), Some(10_000 + i));
        }
        assert_eq!(table.len(), 600);
    }

    #[test]
    fn drain_all_empties_slots_and_bumps_generations() {
        let table = HandleTable::new();
        let mut handles = Vec::new();
        for i in 0..150u32 {
            handles.push(table.insert(make_handle, i));
        }
        assert_eq!(table.remove(handles[10], handle_parts), Some(10));
        assert_eq!(table.len(), 149);

        let mut drained = table.drain_all();
        assert_eq!(drained.len(), 149);
        assert_eq!(table.len(), 0);
        drained.sort_unstable();
        assert!(!drained.contains(&10));
        assert!(table.drain_all().is_empty());

        for &h in &handles {
            assert_eq!(table.get(h, handle_parts), None);
            assert_eq!(table.remove(h, handle_parts), None);
        }

        let reinserted = table.insert(make_handle, 999u32);
        assert_eq!(reinserted.1, 2);
        assert_eq!(table.get(reinserted, handle_parts), Some(999));
        for &h in &handles {
            if h.0 == reinserted.0 {
                assert_eq!(table.get(h, handle_parts), None);
            }
        }
    }

    #[test]
    fn concurrent_stress_no_torn_reads_and_generation_isolation() {
        const MAGIC: u64 = 0xA5A5_5A5A_1234_5678;
        const THREADS: usize = 8;
        const ITERS: u64 = 2_000;

        #[derive(Clone, Debug)]
        struct Payload {
            tid: u64,
            seq: u64,
            check: u64,
        }

        impl Payload {
            fn new(tid: u64, seq: u64) -> Self {
                Self {
                    tid,
                    seq,
                    check: (tid << 32) ^ seq ^ MAGIC,
                }
            }

            fn is_valid(&self) -> bool {
                self.check == ((self.tid << 32) ^ self.seq ^ MAGIC)
            }
        }

        let table = Arc::new(HandleTable::<Payload>::new());
        let shared: Arc<[AtomicU64; 32]> = Arc::new(std::array::from_fn(|_| AtomicU64::new(0)));

        let mut joins = Vec::with_capacity(THREADS);
        for tid in 0..THREADS as u64 {
            let table = Arc::clone(&table);
            let shared = Arc::clone(&shared);
            joins.push(thread::spawn(move || {
                let mut stale = Vec::with_capacity(16);
                for iter in 0..ITERS {
                    let h = table.insert(make_handle, Payload::new(tid, iter));
                    shared[(tid as usize * 4 + (iter as usize & 3)) & 31]
                        .store(pack_handle(h), Ordering::Release);

                    let seen = table
                        .with(h, handle_parts, |p| {
                            assert!(p.is_valid());
                            (p.tid, p.seq)
                        })
                        .expect("own live handle must exist");
                    assert_eq!(seen, (tid, iter));

                    let updated = table
                        .with_mut(h, handle_parts, |p| {
                            assert!(p.is_valid());
                            p.seq = iter + 1;
                            p.check = (p.tid << 32) ^ p.seq ^ MAGIC;
                            p.seq
                        })
                        .expect("own live handle must exist for with_mut");
                    assert_eq!(updated, iter + 1);

                    let cloned = table.get(h, handle_parts).expect("own live handle get");
                    assert!(cloned.is_valid());
                    assert_eq!(cloned.tid, tid);
                    assert_eq!(cloned.seq, iter + 1);

                    let peer_raw = shared[((tid as usize + 3) * 4 + (iter as usize & 3)) & 31]
                        .load(Ordering::Acquire);
                    if peer_raw != 0 {
                        let peer_h = unpack_handle(peer_raw);
                        if let Some(p) = table.get(peer_h, handle_parts) {
                            assert!(p.is_valid());
                        }
                        let _ = table.with(peer_h, handle_parts, |p| assert!(p.is_valid()));
                    }

                    let removed = table
                        .remove(h, handle_parts)
                        .expect("own handle remove must succeed once");
                    assert!(removed.is_valid());
                    assert_eq!(removed.tid, tid);
                    assert_eq!(removed.seq, iter + 1);

                    assert!(table.get(h, handle_parts).is_none());
                    assert!(table.with(h, handle_parts, |_| ()).is_none());
                    assert!(table.remove(h, handle_parts).is_none());

                    if stale.len() == 16 {
                        stale[iter as usize & 15] = h;
                    } else {
                        stale.push(h);
                    }
                    for &old_h in &stale {
                        assert!(table.get(old_h, handle_parts).is_none());
                    }
                }
            }));
        }

        for j in joins {
            j.join().expect("worker thread panicked");
        }
        assert_eq!(table.len(), 0);
        assert!(table.drain_all().is_empty());
    }

    #[test]
    fn concurrent_stale_handles_never_observe_reused_slots() {
        const THREADS: usize = 8;
        const ITERS: usize = 20_000;
        const SHARED: usize = 16;

        #[derive(Clone, Debug, PartialEq, Eq)]
        struct Tagged {
            id: u64,
            check: u64,
        }

        impl Tagged {
            fn new(id: u64) -> Self {
                Self {
                    id,
                    check: !id.rotate_left(17),
                }
            }

            fn is_valid(&self) -> bool {
                self.check == !self.id.rotate_left(17)
            }
        }

        let table = HandleTable::<Tagged>::new();
        let shared: Vec<Mutex<Option<(TestHandle, u64)>>> =
            (0..SHARED).map(|_| Mutex::new(None)).collect();
        let next_id = AtomicU64::new(1);
        let max_generation = AtomicU32::new(0);
        let stale_checks = AtomicU64::new(0);

        thread::scope(|s| {
            for tid in 0..THREADS as u64 {
                let (table, shared, next_id, max_generation, stale_checks) =
                    (&table, &shared, &next_id, &max_generation, &stale_checks);
                s.spawn(move || {
                    let mut retired: VecDeque<(TestHandle, u64)> = VecDeque::new();
                    let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ (tid + 1);
                    for _ in 0..ITERS {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        let slot = &shared[rng as usize % SHARED];
                        match (rng >> 32) % 4 {
                            0 => {
                                let id = next_id.fetch_add(1, Ordering::Relaxed);
                                let h = table.insert(make_handle, Tagged::new(id));
                                max_generation.fetch_max(h.1, Ordering::Relaxed);
                                let evicted = slot.lock().unwrap().replace((h, id));
                                if let Some((old_h, old_id)) = evicted {
                                    let removed = table.remove(old_h, handle_parts);
                                    assert_eq!(removed, Some(Tagged::new(old_id)));
                                    retired.push_back((old_h, old_id));
                                }
                            }
                            1 => {
                                let taken = slot.lock().unwrap().take();
                                if let Some((h, id)) = taken {
                                    let removed = table.remove(h, handle_parts);
                                    assert_eq!(removed.map(|t| t.id), Some(id));
                                    assert_eq!(table.remove(h, handle_parts), None);
                                    retired.push_back((h, id));
                                }
                            }
                            _ => {
                                let published = *slot.lock().unwrap();
                                if let Some((h, id)) = published {
                                    if let Some(v) = table.get(h, handle_parts) {
                                        assert!(v.is_valid());
                                        assert_eq!(
                                            v.id, id,
                                            "live handle resolved to another value"
                                        );
                                    }
                                    let seen = table.with(h, handle_parts, |v| {
                                        assert!(v.is_valid());
                                        v.id
                                    });
                                    assert!(seen.is_none_or(|seen| seen == id));
                                }
                            }
                        }
                        for &(old_h, old_id) in retired.iter().rev().take(4) {
                            let stale = table.with(old_h, handle_parts, |v| v.id);
                            assert_eq!(
                                stale, None,
                                "stale handle for id {old_id} resolved to {stale:?}"
                            );
                            assert!(table.get(old_h, handle_parts).is_none());
                            stale_checks.fetch_add(1, Ordering::Relaxed);
                        }
                        if retired.len() > 64 {
                            retired.pop_front();
                        }
                    }
                });
            }
        });

        let mut live = 0;
        for slot in &shared {
            if let Some((h, id)) = slot.lock().unwrap().take() {
                assert_eq!(table.remove(h, handle_parts).map(|t| t.id), Some(id));
                live += 1;
            }
        }
        assert!(live <= SHARED);
        assert_eq!(table.len(), 0);
        assert!(
            max_generation.load(Ordering::Relaxed) > 2,
            "slots were never reused"
        );
        assert!(stale_checks.load(Ordering::Relaxed) > 10_000);
    }
}

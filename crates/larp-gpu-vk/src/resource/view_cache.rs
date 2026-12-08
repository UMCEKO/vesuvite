use std::cell::UnsafeCell;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};
use std::sync::{Mutex, RwLock};

use larp_gpu_abi::{BackendError, BackendResult};

#[cfg(test)]
mod tests;

const HASH_SEED: u64 = 0x243F_6A88_85A3_08D3;
const HASH_MUL: u64 = 0x9E37_79B9_7F4A_7C15;
const MIN_CAPACITY: usize = 4;

#[inline]
fn fold_mul(a: u64, b: u64) -> u64 {
    let full = u128::from(a) * u128::from(b);
    (full as u64) ^ ((full >> 64) as u64)
}

// Fold-multiply keeps entropy of 256-aligned offsets in the low bits that pick the bucket.
struct ViewKeyHasher(u64);

impl Default for ViewKeyHasher {
    #[inline]
    fn default() -> Self {
        Self(HASH_SEED)
    }
}

impl Hasher for ViewKeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.write_u64(u64::from_le_bytes(chunk.try_into().expect("8-byte chunk")));
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rest.len()].copy_from_slice(rest);
            self.write_u64(u64::from_le_bytes(tail) ^ ((rest.len() as u64) << 56));
        }
    }

    #[inline]
    fn write_u64(&mut self, word: u64) {
        self.0 = fold_mul(self.0 ^ word, HASH_MUL);
    }

    #[inline]
    fn write_u32(&mut self, word: u32) {
        self.write_u64(u64::from(word));
    }

    #[inline]
    fn write_i32(&mut self, word: i32) {
        self.write_u64(u64::from(word as u32));
    }

    #[inline]
    fn write_usize(&mut self, word: usize) {
        self.write_u64(word as u64);
    }
}

#[inline]
fn hash_key<K: Hash>(key: &K) -> u64 {
    let mut hasher = ViewKeyHasher::default();
    key.hash(&mut hasher);
    hasher.finish()
}

#[inline]
fn tag_of(hash: u64) -> u32 {
    ((hash >> 32) as u32) | 1
}

struct Slot<K, V> {
    tag: AtomicU32,
    kv: UnsafeCell<MaybeUninit<(K, V)>>,
}

struct Table<K, V> {
    slots: Box<[Slot<K, V>]>,
}

// SAFETY: `kv` is written once while `tag == 0`, published by a Release store of the tag, and never written again.
unsafe impl<K: Send + Sync, V: Send + Sync> Sync for Table<K, V> {}

impl<K: Copy + Eq + Hash, V: Copy> Table<K, V> {
    fn with_capacity(capacity: usize) -> Box<Self> {
        debug_assert!(capacity.is_power_of_two());
        let slots = (0..capacity)
            .map(|_| Slot {
                tag: AtomicU32::new(0),
                kv: UnsafeCell::new(MaybeUninit::uninit()),
            })
            .collect();
        Box::new(Self { slots })
    }

    #[inline]
    fn mask(&self) -> usize {
        self.slots.len() - 1
    }

    #[inline]
    fn find(&self, hash: u64, key: &K) -> Option<V> {
        let tag = tag_of(hash);
        let mask = self.mask();
        let mut i = hash as usize & mask;
        loop {
            let slot = &self.slots[i];
            let seen = slot.tag.load(Ordering::Acquire);
            if seen == 0 {
                return None;
            }
            if seen == tag {
                // SAFETY: a non-zero tag read with Acquire makes the one-time `kv` write visible and final.
                let (k, v) = unsafe { (*slot.kv.get()).assume_init_ref() };
                if k == key {
                    return Some(*v);
                }
            }
            i = (i + 1) & mask;
        }
    }

    fn insert_unique(&self, hash: u64, key: K, val: V) {
        let mask = self.mask();
        let mut i = hash as usize & mask;
        while self.slots[i].tag.load(Ordering::Relaxed) != 0 {
            i = (i + 1) & mask;
        }
        let slot = &self.slots[i];
        // SAFETY: the writer lock excludes other writers and readers never touch `kv` while `tag == 0`.
        unsafe {
            (*slot.kv.get()).write((key, val));
        }
        slot.tag.store(tag_of(hash), Ordering::Release);
    }

    fn entries(&self) -> impl Iterator<Item = (K, V)> + '_ {
        self.slots.iter().filter_map(|slot| {
            if slot.tag.load(Ordering::Acquire) == 0 {
                return None;
            }
            // SAFETY: same publication argument as `find`.
            Some(unsafe { *(*slot.kv.get()).assume_init_ref() })
        })
    }
}

struct Writer<K, V> {
    len: usize,
    // Boxed so published addresses survive Vec growth; superseded tables stay alive for in-flight readers.
    #[allow(clippy::vec_box)]
    tables: Vec<Box<Table<K, V>>>,
}

// Append-only view map: lookups only load atomics (no lock, no RMW); inserts serialize on `writer`.
pub(super) struct ViewCache<K, V> {
    alive: RwLock<bool>,
    table: AtomicPtr<Table<K, V>>,
    writer: Mutex<Writer<K, V>>,
    _owns: PhantomData<Table<K, V>>,
}

impl<K: Copy + Eq + Hash, V: Copy> ViewCache<K, V> {
    pub(super) fn new() -> Self {
        Self {
            alive: RwLock::new(true),
            table: AtomicPtr::new(ptr::null_mut()),
            writer: Mutex::new(Writer {
                len: 0,
                tables: Vec::new(),
            }),
            _owns: PhantomData,
        }
    }

    #[inline]
    fn current(&self) -> Option<&Table<K, V>> {
        // SAFETY: a non-null pointer targets a table owned by `writer.tables`, which only grows until `self` drops.
        unsafe { self.table.load(Ordering::Acquire).as_ref() }
    }

    #[inline]
    pub(super) fn get_cached(&self, key: &K) -> Option<V> {
        self.current()?.find(hash_key(key), key)
    }

    pub(super) fn get_or_create(
        &self,
        key: K,
        kind: &'static str,
        create: impl FnOnce() -> BackendResult<V>,
        destroy: impl FnOnce(V),
    ) -> BackendResult<V> {
        // Hold per-resource alive read lock outside table and map locks so destruction waits.
        let alive = self.alive.read().unwrap_or_else(|e| e.into_inner());
        if !*alive {
            return Err(BackendError::InvalidHandle(kind));
        }
        let hash = hash_key(&key);
        if let Some(view) = self.current().and_then(|t| t.find(hash, &key)) {
            return Ok(view);
        }
        let created = create()?;
        if let Some(existing) = self.insert_or_get(hash, key, created) {
            destroy(created);
            return Ok(existing);
        }
        Ok(created)
    }

    fn insert_or_get(&self, hash: u64, key: K, val: V) -> Option<V> {
        let mut writer = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        let current = self.current();
        if let Some(existing) = current.and_then(|t| t.find(hash, &key)) {
            return Some(existing);
        }
        let capacity = current.map_or(0, |t| t.slots.len());
        writer.len += 1;
        let table = if writer.len * 2 > capacity {
            let next = Table::with_capacity((capacity * 2).max(MIN_CAPACITY));
            for (k, v) in current.into_iter().flat_map(Table::entries) {
                next.insert_unique(hash_key(&k), k, v);
            }
            writer.tables.push(next);
            let published = writer.tables.last().expect("table just pushed");
            self.table.store(
                ptr::from_ref::<Table<K, V>>(published).cast_mut(),
                Ordering::Release,
            );
            &**published
        } else {
            current.expect("non-zero capacity implies a table")
        };
        table.insert_unique(hash, key, val);
        None
    }

    pub(super) fn destroy_all(&self, mut destroy: impl FnMut(V)) {
        let mut alive = self.alive.write().unwrap_or_else(|e| e.into_inner());
        *alive = false;
        let mut writer = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        let retired = self.table.swap(ptr::null_mut(), Ordering::AcqRel);
        // SAFETY: the swapped-out table is still owned by `writer.tables`.
        if let Some(table) = unsafe { retired.as_ref() } {
            for (_, view) in table.entries() {
                destroy(view);
            }
        }
        writer.len = 0;
    }

    #[cfg(test)]
    fn capacity(&self) -> usize {
        self.current().map_or(0, |t| t.slots.len())
    }
}

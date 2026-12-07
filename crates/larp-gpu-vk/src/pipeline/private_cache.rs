use std::cell::Cell;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock, RwLockReadGuard};

use ash::vk;
use larp_gpu_abi::pipeline::CompileScope;

use crate::device::VkDevice;

thread_local! {
    static SCOPE: Cell<CompileScope> = const { Cell::new(CompileScope::Default) };
}

pub(crate) fn current_compile_scope() -> CompileScope {
    SCOPE.with(Cell::get)
}

pub(crate) fn set_compile_scope(scope: CompileScope) -> CompileScope {
    SCOPE.with(|s| s.replace(scope))
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) trait CacheOps: Send + Sync {
    type Raw: Copy + PartialEq + Send;
    fn create(&self) -> Option<Self::Raw>;
    fn destroy(&self, raw: Self::Raw);
    fn merge(&self, dst: Self::Raw, srcs: &[Self::Raw]) -> bool;
}

pub(super) struct VkCacheOps(pub(super) Arc<VkDevice>);

impl CacheOps for VkCacheOps {
    type Raw = vk::PipelineCache;

    fn create(&self) -> Option<vk::PipelineCache> {
        let info = vk::PipelineCacheCreateInfo::default();
        match unsafe { self.0.raw.create_pipeline_cache(&info, None) } {
            Ok(raw) => Some(raw),
            Err(e) => {
                tracing::warn!(error = ?e, "failed to create private Vulkan pipeline cache");
                None
            }
        }
    }

    fn destroy(&self, raw: vk::PipelineCache) {
        unsafe { self.0.raw.destroy_pipeline_cache(raw, None) };
    }

    fn merge(&self, dst: vk::PipelineCache, srcs: &[vk::PipelineCache]) -> bool {
        match unsafe { self.0.raw.merge_pipeline_caches(dst, srcs) } {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!(error = ?e, "failed to merge private Vulkan pipeline caches");
                false
            }
        }
    }
}

struct SlotState<R> {
    raw: Option<R>,
    in_use: bool,
    dirty: bool,
}

struct Slot<R> {
    state: Mutex<SlotState<R>>,
    idle: Condvar,
}

impl<R> Slot<R> {
    fn new() -> Self {
        Self {
            state: Mutex::new(SlotState {
                raw: None,
                in_use: false,
                dirty: false,
            }),
            idle: Condvar::new(),
        }
    }
}

enum LeaseKind<'a, O: CacheOps> {
    Unused,
    Main(#[allow(dead_code)] RwLockReadGuard<'a, ()>),
    Private {
        pool: &'a PrivateCachePool<O>,
        slot: Arc<Slot<O::Raw>>,
    },
}

pub(super) struct CacheLease<'a, O: CacheOps, K> {
    kind: LeaseKind<'a, O>,
    _keep: Option<K>,
}

impl<'a, O: CacheOps, K> CacheLease<'a, O, K> {
    pub(super) fn unused() -> Self {
        Self {
            kind: LeaseKind::Unused,
            _keep: None,
        }
    }
}

impl<O: CacheOps, K> Drop for CacheLease<'_, O, K> {
    fn drop(&mut self) {
        if let LeaseKind::Private { pool, slot } = &self.kind {
            pool.release(slot);
        }
    }
}

pub(super) struct PrivateCachePool<O: CacheOps> {
    ops: O,
    free: Mutex<Vec<Arc<Slot<O::Raw>>>>,
    all: Mutex<Vec<Arc<Slot<O::Raw>>>>,
    main_use: RwLock<()>,
}

impl<O: CacheOps> PrivateCachePool<O> {
    pub(super) fn new(ops: O) -> Self {
        Self {
            ops,
            free: Mutex::new(Vec::new()),
            all: Mutex::new(Vec::new()),
            main_use: RwLock::new(()),
        }
    }

    pub(super) fn lease_main<K>(
        &self,
        main: impl FnOnce() -> Option<(O::Raw, K)>,
    ) -> (CacheLease<'_, O, K>, Option<O::Raw>) {
        let guard = self.main_use.read().unwrap_or_else(|e| e.into_inner());
        match main() {
            Some((raw, keep)) => (
                CacheLease {
                    kind: LeaseKind::Main(guard),
                    _keep: Some(keep),
                },
                Some(raw),
            ),
            None => (CacheLease::unused(), None),
        }
    }

    pub(super) fn lease_private<K>(&self) -> (CacheLease<'_, O, K>, Option<O::Raw>) {
        let popped = lock(&self.free).pop();
        let slot = popped.unwrap_or_else(|| {
            let slot = Arc::new(Slot::new());
            lock(&self.all).push(Arc::clone(&slot));
            slot
        });
        let raw = {
            let mut st = lock(&slot.state);
            if st.raw.is_none() {
                st.raw = self.ops.create();
            }
            st.in_use = true;
            st.dirty = true;
            st.raw
        };
        (
            CacheLease {
                kind: LeaseKind::Private { pool: self, slot },
                _keep: None,
            },
            raw,
        )
    }

    fn release(&self, slot: &Arc<Slot<O::Raw>>) {
        {
            let mut st = lock(&slot.state);
            st.in_use = false;
        }
        slot.idle.notify_all();
        lock(&self.free).push(Arc::clone(slot));
    }

    pub(super) fn merge_into<G>(&self, main: impl FnOnce() -> Option<(O::Raw, G)>) -> bool {
        let _exclusive = self.main_use.write().unwrap_or_else(|e| e.into_inner());
        let Some((dst, _keep)) = main() else {
            return false;
        };
        let slots: Vec<Arc<Slot<O::Raw>>> = lock(&self.all).clone();
        let mut guards: Vec<MutexGuard<'_, SlotState<O::Raw>>> = Vec::with_capacity(slots.len());
        for slot in &slots {
            let mut st = lock(&slot.state);
            while st.in_use {
                st = slot.idle.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            guards.push(st);
        }
        let srcs: Vec<O::Raw> = guards
            .iter()
            .filter(|g| g.dirty)
            .filter_map(|g| g.raw)
            .collect();
        if srcs.is_empty() || !self.ops.merge(dst, &srcs) {
            return false;
        }
        for g in guards.iter_mut().filter(|g| g.dirty) {
            if let Some(old) = g.raw.take() {
                self.ops.destroy(old);
            }
            g.raw = self.ops.create();
            g.dirty = false;
        }
        true
    }

    pub(super) fn destroy_all(&self) {
        let slots: Vec<Arc<Slot<O::Raw>>> = std::mem::take(&mut *lock(&self.all));
        lock(&self.free).clear();
        for slot in &slots {
            let mut st = lock(&slot.state);
            while st.in_use {
                st = slot.idle.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            if let Some(raw) = st.raw.take() {
                self.ops.destroy(raw);
            }
        }
    }
}

impl<O: CacheOps> Drop for PrivateCachePool<O> {
    fn drop(&mut self) {
        self.destroy_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    const MAIN: u32 = 1000;

    #[derive(Default)]
    struct MockState {
        next: AtomicU32,
        live: Mutex<Vec<u32>>,
        merges: Mutex<Vec<Vec<u32>>>,
        fail_merge: AtomicBool,
    }

    #[derive(Clone, Default)]
    struct Mock(Arc<MockState>);

    impl CacheOps for Mock {
        type Raw = u32;

        fn create(&self) -> Option<u32> {
            let id = self.0.next.fetch_add(1, Ordering::SeqCst) + 1;
            lock(&self.0.live).push(id);
            Some(id)
        }

        fn destroy(&self, raw: u32) {
            let mut live = lock(&self.0.live);
            let pos = live.iter().position(|&r| r == raw).expect("destroy of unknown cache");
            live.remove(pos);
        }

        fn merge(&self, dst: u32, srcs: &[u32]) -> bool {
            assert_eq!(dst, MAIN);
            if self.0.fail_merge.load(Ordering::SeqCst) {
                return false;
            }
            lock(&self.0.merges).push(srcs.to_vec());
            true
        }
    }

    fn main_cache() -> Option<(u32, ())> {
        Some((MAIN, ()))
    }

    #[test]
    fn checkout_returns_and_reuses_private_cache() {
        let mock = Mock::default();
        let pool = PrivateCachePool::new(mock.clone());
        let (lease, raw) = pool.lease_private::<()>();
        let first = raw.expect("raw");
        drop(lease);
        let (_lease, raw) = pool.lease_private::<()>();
        assert_eq!(raw, Some(first));
        assert_eq!(mock.0.next.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn concurrent_checkout_creates_second_cache() {
        let mock = Mock::default();
        let pool = PrivateCachePool::new(mock.clone());
        let (l1, r1) = pool.lease_private::<()>();
        let (l2, r2) = pool.lease_private::<()>();
        assert_ne!(r1, r2);
        assert_eq!(mock.0.next.load(Ordering::SeqCst), 2);
        drop(l1);
        drop(l2);
        let (_l3, r3) = pool.lease_private::<()>();
        assert!(r3 == r1 || r3 == r2);
        assert_eq!(mock.0.next.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn merge_waits_for_checked_out_cache_and_includes_it() {
        let mock = Mock::default();
        let pool = Arc::new(PrivateCachePool::new(mock.clone()));
        let (lease, raw) = pool.lease_private::<()>();
        let held = raw.expect("raw");
        let (idle_lease, idle_raw) = pool.lease_private::<()>();
        let idle = idle_raw.expect("raw");
        drop(idle_lease);

        let (tx, rx) = mpsc::channel();
        let merger = {
            let pool = Arc::clone(&pool);
            std::thread::spawn(move || {
                let merged = pool.merge_into(main_cache);
                tx.send(merged).expect("send");
            })
        };
        assert!(rx.recv_timeout(Duration::from_millis(150)).is_err());
        assert!(lock(&mock.0.merges).is_empty());
        drop(lease);
        assert!(rx.recv_timeout(Duration::from_secs(10)).expect("merge done"));
        merger.join().expect("join");

        let merges = lock(&mock.0.merges);
        assert_eq!(merges.len(), 1);
        assert!(merges[0].contains(&held));
        assert!(merges[0].contains(&idle));
    }

    #[test]
    fn merge_recreates_sources_and_skips_clean_slots() {
        let mock = Mock::default();
        let pool = PrivateCachePool::new(mock.clone());
        let (lease, raw) = pool.lease_private::<()>();
        let old = raw.expect("raw");
        drop(lease);
        assert!(pool.merge_into(main_cache));
        {
            let live = lock(&mock.0.live);
            assert_eq!(live.len(), 1);
            assert!(!live.contains(&old));
        }
        assert!(!pool.merge_into(main_cache));
        assert_eq!(lock(&mock.0.merges).len(), 1);
        let (_lease, raw) = pool.lease_private::<()>();
        assert_ne!(raw, Some(old));
        assert_eq!(lock(&mock.0.live).len(), 1);
    }

    #[test]
    fn failed_merge_keeps_sources_dirty() {
        let mock = Mock::default();
        let pool = PrivateCachePool::new(mock.clone());
        drop(pool.lease_private::<()>().0);
        mock.0.fail_merge.store(true, Ordering::SeqCst);
        assert!(!pool.merge_into(main_cache));
        mock.0.fail_merge.store(false, Ordering::SeqCst);
        assert!(pool.merge_into(main_cache));
    }

    #[test]
    fn merge_without_main_cache_is_noop() {
        let mock = Mock::default();
        let pool = PrivateCachePool::new(mock.clone());
        drop(pool.lease_private::<()>().0);
        assert!(!pool.merge_into(|| None::<(u32, ())>));
        assert!(lock(&mock.0.merges).is_empty());
    }

    #[test]
    fn main_lease_blocks_merge_until_released() {
        let mock = Mock::default();
        let pool = Arc::new(PrivateCachePool::new(mock.clone()));
        drop(pool.lease_private::<()>().0);
        let (lease, raw) = pool.lease_main(main_cache);
        assert_eq!(raw, Some(MAIN));
        let (tx, rx) = mpsc::channel();
        let merger = {
            let pool = Arc::clone(&pool);
            std::thread::spawn(move || {
                tx.send(pool.merge_into(main_cache)).expect("send");
            })
        };
        assert!(rx.recv_timeout(Duration::from_millis(150)).is_err());
        drop(lease);
        assert!(rx.recv_timeout(Duration::from_secs(10)).expect("merge done"));
        merger.join().expect("join");
    }

    #[test]
    fn drop_destroys_every_private_cache() {
        let mock = Mock::default();
        {
            let pool = PrivateCachePool::new(mock.clone());
            let (l1, _) = pool.lease_private::<()>();
            let (l2, _) = pool.lease_private::<()>();
            drop(l1);
            drop(l2);
            assert_eq!(lock(&mock.0.live).len(), 2);
        }
        assert!(lock(&mock.0.live).is_empty());
    }

    #[test]
    fn compile_scope_is_thread_local_and_returns_previous() {
        assert_eq!(current_compile_scope(), CompileScope::Default);
        assert_eq!(set_compile_scope(CompileScope::Prewarm), CompileScope::Default);
        assert_eq!(current_compile_scope(), CompileScope::Prewarm);
        std::thread::spawn(|| assert_eq!(current_compile_scope(), CompileScope::Default))
            .join()
            .expect("join");
        assert_eq!(set_compile_scope(CompileScope::Default), CompileScope::Prewarm);
    }
}

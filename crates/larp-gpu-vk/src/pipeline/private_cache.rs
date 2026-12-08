use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock, RwLockReadGuard, TryLockError};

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
    dirty_epoch: AtomicU64,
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
            dirty_epoch: AtomicU64::new(u64::MAX),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MergeMode {
    Opportunistic,
    Final,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MergeOutcome {
    Merged { flushed_before_epoch: u64 },
    NothingDirty,
    Busy,
    Failed,
}

struct Skipped {
    dirty: usize,
    min_epoch: u64,
}

impl Skipped {
    fn note<R>(&mut self, slot: &Slot<R>) {
        self.dirty += 1;
        self.min_epoch = self.min_epoch.min(slot.dirty_epoch.load(Ordering::Acquire));
    }
}

fn acquire_idle<'a, R>(slot: &'a Slot<R>, mode: MergeMode, skipped: &mut Skipped) -> Option<MutexGuard<'a, SlotState<R>>> {
    match mode {
        MergeMode::Final => {
            let mut st = lock(&slot.state);
            while st.in_use {
                st = slot.idle.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            if st.dirty { Some(st) } else { None }
        }
        MergeMode::Opportunistic => {
            let st = match slot.state.try_lock() {
                Ok(st) => st,
                Err(TryLockError::Poisoned(e)) => e.into_inner(),
                Err(TryLockError::WouldBlock) => {
                    skipped.note(slot);
                    return None;
                }
            };
            if st.in_use {
                if st.dirty {
                    skipped.note(slot);
                }
                return None;
            }
            if st.dirty { Some(st) } else { None }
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
    harvest: Mutex<Vec<Arc<Slot<O::Raw>>>>,
    harvest_before_epoch: AtomicU64,
    epoch: AtomicU64,
    main_use: RwLock<()>,
}

impl<O: CacheOps> PrivateCachePool<O> {
    pub(super) fn new(ops: O) -> Self {
        Self {
            ops,
            free: Mutex::new(Vec::new()),
            all: Mutex::new(Vec::new()),
            harvest: Mutex::new(Vec::new()),
            harvest_before_epoch: AtomicU64::new(0),
            epoch: AtomicU64::new(1),
            main_use: RwLock::new(()),
        }
    }

    pub(super) fn current_epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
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
            if st.raw.is_some() && !st.dirty {
                slot.dirty_epoch.store(self.epoch.load(Ordering::Acquire), Ordering::Release);
                st.dirty = true;
            }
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
        let dirty_epoch = {
            let mut st = lock(&slot.state);
            st.in_use = false;
            if st.dirty {
                Some(slot.dirty_epoch.load(Ordering::Relaxed))
            } else {
                None
            }
        };
        slot.idle.notify_all();
        if let Some(dirty_epoch) = dirty_epoch {
            let bound = self.harvest_before_epoch.load(Ordering::Acquire);
            if bound != 0 && dirty_epoch != 0 && dirty_epoch < bound {
                let mut h = lock(&self.harvest);
                let active = self.harvest_before_epoch.load(Ordering::Acquire);
                let current_epoch = slot.dirty_epoch.load(Ordering::Acquire);
                if active != 0 && current_epoch != 0 && current_epoch < active {
                    h.push(Arc::clone(slot));
                    return;
                }
            }
        }
        lock(&self.free).push(Arc::clone(slot));
    }

    fn return_harvested(&self, mut harvested: Vec<Arc<Slot<O::Raw>>>, clear_harvest: bool) {
        if clear_harvest {
            let mut h = lock(&self.harvest);
            self.harvest_before_epoch.store(0, Ordering::Release);
            harvested.extend(std::mem::take(&mut *h));
        }
        if !harvested.is_empty() {
            lock(&self.free).extend(harvested);
        }
    }

    fn arm_harvest(&self, bound: u64) {
        let _h = lock(&self.harvest);
        self.harvest_before_epoch.store(bound, Ordering::Release);
    }

    pub(super) fn merge_into<G>(&self, main: impl FnOnce() -> Option<(O::Raw, G)>, mode: MergeMode) -> MergeOutcome {
        let _exclusive = match mode {
            MergeMode::Final => self.main_use.write().unwrap_or_else(|e| e.into_inner()),
            MergeMode::Opportunistic => match self.main_use.try_write() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(e)) => e.into_inner(),
                Err(TryLockError::WouldBlock) => return MergeOutcome::Busy,
            },
        };
        let Some((dst, _keep)) = main() else {
            return MergeOutcome::NothingDirty;
        };
        let harvested = {
            let mut h = lock(&self.harvest);
            self.harvest_before_epoch.store(0, Ordering::Release);
            std::mem::take(&mut *h)
        };
        let slots: Vec<Arc<Slot<O::Raw>>> = lock(&self.all).clone();
        let mut skipped = Skipped { dirty: 0, min_epoch: u64::MAX };
        let mut guards: Vec<(&Slot<O::Raw>, MutexGuard<'_, SlotState<O::Raw>>)> = Vec::with_capacity(slots.len());
        guards.extend(
            slots
                .iter()
                .filter_map(|slot| acquire_idle(slot, mode, &mut skipped).map(|g| (slot.as_ref(), g))),
        );
        let next_harvest = if skipped.dirty > 0 {
            let scanned_epoch = self.epoch.fetch_add(1, Ordering::AcqRel);
            skipped.min_epoch = skipped.min_epoch.min(scanned_epoch);
            Some(scanned_epoch.saturating_add(1))
        } else {
            None
        };
        let srcs: Vec<O::Raw> = guards.iter().filter_map(|(_, g)| g.raw).collect();
        if srcs.is_empty() {
            drop(guards);
            self.return_harvested(harvested, next_harvest.is_none());
            if let Some(bound) = next_harvest {
                self.arm_harvest(bound);
                return MergeOutcome::Busy;
            }
            return MergeOutcome::NothingDirty;
        }
        if !self.ops.merge(dst, &srcs) {
            drop(guards);
            self.return_harvested(harvested, true);
            return MergeOutcome::Failed;
        }
        for (slot, g) in &mut guards {
            if let Some(old) = g.raw.take() {
                self.ops.destroy(old);
            }
            g.raw = self.ops.create();
            slot.dirty_epoch.store(u64::MAX, Ordering::Release);
            g.dirty = false;
        }
        drop(guards);
        self.return_harvested(harvested, next_harvest.is_none());
        if let Some(bound) = next_harvest {
            self.arm_harvest(bound);
        }
        MergeOutcome::Merged { flushed_before_epoch: skipped.min_epoch }
    }

    pub(super) fn destroy_all(&self) {
        let slots: Vec<Arc<Slot<O::Raw>>> = std::mem::take(&mut *lock(&self.all));
        lock(&self.free).clear();
        {
            let mut h = lock(&self.harvest);
            self.harvest_before_epoch.store(0, Ordering::Release);
            h.clear();
        }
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
    const COMPLETE: MergeOutcome = MergeOutcome::Merged { flushed_before_epoch: u64::MAX };

    struct MergeGate {
        entered: Mutex<mpsc::Sender<()>>,
        proceed: Mutex<mpsc::Receiver<()>>,
    }

    #[derive(Default)]
    struct MockState {
        next: AtomicU32,
        live: Mutex<Vec<u32>>,
        merges: Mutex<Vec<Vec<u32>>>,
        fail_merge: AtomicBool,
        gate: Mutex<Option<Arc<MergeGate>>>,
    }

    #[derive(Clone, Default)]
    struct Mock(Arc<MockState>);

    impl Mock {
        fn install_gate(&self) -> (mpsc::Receiver<()>, mpsc::Sender<()>) {
            let (entered_tx, entered_rx) = mpsc::channel();
            let (proceed_tx, proceed_rx) = mpsc::channel();
            *lock(&self.0.gate) = Some(Arc::new(MergeGate {
                entered: Mutex::new(entered_tx),
                proceed: Mutex::new(proceed_rx),
            }));
            (entered_rx, proceed_tx)
        }

        fn clear_gate(&self) {
            *lock(&self.0.gate) = None;
        }
    }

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
            let gate = lock(&self.0.gate).clone();
            if let Some(gate) = gate {
                let _ = lock(&gate.entered).send(());
                let _ = lock(&gate.proceed).recv();
            }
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
                let merged = pool.merge_into(main_cache, MergeMode::Final);
                tx.send(merged).expect("send");
            })
        };
        assert!(rx.recv_timeout(Duration::from_millis(150)).is_err());
        assert!(lock(&mock.0.merges).is_empty());
        drop(lease);
        assert_eq!(rx.recv_timeout(Duration::from_secs(10)).expect("merge done"), COMPLETE);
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
        assert_eq!(pool.merge_into(main_cache, MergeMode::Final), COMPLETE);
        {
            let live = lock(&mock.0.live);
            assert_eq!(live.len(), 1);
            assert!(!live.contains(&old));
        }
        assert_eq!(pool.merge_into(main_cache, MergeMode::Final), MergeOutcome::NothingDirty);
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
        assert_eq!(pool.merge_into(main_cache, MergeMode::Final), MergeOutcome::Failed);
        mock.0.fail_merge.store(false, Ordering::SeqCst);
        assert_eq!(pool.merge_into(main_cache, MergeMode::Final), COMPLETE);
    }

    #[test]
    fn merge_without_main_cache_is_noop() {
        let mock = Mock::default();
        let pool = PrivateCachePool::new(mock.clone());
        drop(pool.lease_private::<()>().0);
        assert_eq!(pool.merge_into(|| None::<(u32, ())>, MergeMode::Final), MergeOutcome::NothingDirty);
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
                tx.send(pool.merge_into(main_cache, MergeMode::Final)).expect("send");
            })
        };
        assert!(rx.recv_timeout(Duration::from_millis(150)).is_err());
        drop(lease);
        assert_eq!(rx.recv_timeout(Duration::from_secs(10)).expect("merge done"), COMPLETE);
        merger.join().expect("join");
    }

    #[test]
    fn opportunistic_merge_skips_in_use_slot_without_waiting() {
        let mock = Mock::default();
        let pool = PrivateCachePool::new(mock.clone());
        let (held_lease, held_raw) = pool.lease_private::<()>();
        let held = held_raw.expect("raw");
        let (idle_lease, idle_raw) = pool.lease_private::<()>();
        let idle = idle_raw.expect("raw");
        drop(idle_lease);

        let began = std::time::Instant::now();
        let outcome = pool.merge_into(main_cache, MergeMode::Opportunistic);
        assert!(began.elapsed() < Duration::from_millis(150));
        assert_eq!(outcome, MergeOutcome::Merged { flushed_before_epoch: 1 });
        assert_eq!(*lock(&mock.0.merges), vec![vec![idle]]);
        assert!(lock(&mock.0.live).contains(&held));

        drop(held_lease);
        assert_eq!(
            pool.merge_into(main_cache, MergeMode::Opportunistic),
            COMPLETE
        );
        let merges = lock(&mock.0.merges);
        assert_eq!(merges.len(), 2);
        assert_eq!(merges[1], vec![held]);
    }

    #[test]
    fn opportunistic_merge_returns_busy_when_main_is_leased() {
        let mock = Mock::default();
        let pool = PrivateCachePool::new(mock.clone());
        let (private_lease, private_raw) = pool.lease_private::<()>();
        let private = private_raw.expect("raw");
        drop(private_lease);
        let (main_lease, raw) = pool.lease_main(main_cache);
        assert_eq!(raw, Some(MAIN));

        let began = std::time::Instant::now();
        assert_eq!(pool.merge_into(main_cache, MergeMode::Opportunistic), MergeOutcome::Busy);
        assert!(began.elapsed() < Duration::from_millis(150));
        assert!(lock(&mock.0.merges).is_empty());

        drop(main_lease);
        assert_eq!(
            pool.merge_into(main_cache, MergeMode::Opportunistic),
            COMPLETE
        );
        assert_eq!(*lock(&mock.0.merges), vec![vec![private]]);
    }

    #[test]
    fn opportunistic_merge_harvests_busy_slot_after_release() {
        let mock = Mock::default();
        let pool = PrivateCachePool::new(mock.clone());
        let (lease_a, raw_a) = pool.lease_private::<()>();
        let a = raw_a.expect("raw");
        assert_eq!(pool.current_epoch(), 1);
        assert_eq!(pool.merge_into(main_cache, MergeMode::Opportunistic), MergeOutcome::Busy);
        assert_eq!(pool.harvest_before_epoch.load(Ordering::Acquire), 2);
        assert_eq!(pool.current_epoch(), 2);

        drop(lease_a);
        let (lease_b, raw_b) = pool.lease_private::<()>();
        let b = raw_b.expect("raw");
        assert_ne!(a, b);
        assert_eq!(
            pool.merge_into(main_cache, MergeMode::Opportunistic),
            MergeOutcome::Merged { flushed_before_epoch: 2 }
        );
        assert_eq!(*lock(&mock.0.merges), vec![vec![a]]);
        assert_eq!(pool.current_epoch(), 3);

        drop(lease_b);
        assert_eq!(
            pool.merge_into(main_cache, MergeMode::Opportunistic),
            COMPLETE
        );
        assert_eq!(*lock(&mock.0.merges), vec![vec![a], vec![b]]);
    }

    #[test]
    fn harvest_before_epoch_bounds_slot_growth_during_continuous_prewarm() {
        let mock = Mock::default();
        let pool = PrivateCachePool::new(mock.clone());
        let (lease_a, raw_a) = pool.lease_private::<()>();
        let a = raw_a.expect("raw");
        assert_eq!(pool.merge_into(main_cache, MergeMode::Opportunistic), MergeOutcome::Busy);
        assert_eq!(pool.harvest_before_epoch.load(Ordering::Acquire), 2);
        assert_eq!(pool.current_epoch(), 2);

        for _ in 0..20 {
            drop(pool.lease_private::<()>().0);
        }
        assert!(lock(&pool.all).len() <= 3);
        assert!(lock(&pool.harvest).is_empty());

        drop(lease_a);
        assert_eq!(lock(&pool.harvest).len(), 1);
        assert!(matches!(
            pool.merge_into(main_cache, MergeMode::Opportunistic),
            MergeOutcome::Merged { .. }
        ));
        assert_eq!(pool.harvest_before_epoch.load(Ordering::Acquire), 0);
        assert!(lock(&pool.harvest).is_empty());
        assert_eq!(lock(&pool.free).len(), lock(&pool.all).len());
        assert!(lock(&mock.0.merges)[0].contains(&a));
    }

    #[test]
    fn release_after_settled_merge_never_strands_clean_slot_in_harvest() {
        let mock = Mock::default();
        let pool = PrivateCachePool::new(mock.clone());
        let (lease_a, _) = pool.lease_private::<()>();
        assert_eq!(pool.merge_into(main_cache, MergeMode::Opportunistic), MergeOutcome::Busy);
        drop(lease_a);
        assert_eq!(pool.merge_into(main_cache, MergeMode::Final), COMPLETE);
        assert!(lock(&pool.harvest).is_empty());
        assert_eq!(lock(&pool.free).len(), 1);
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

    fn assert_clean_slot_unlocked_during_merge(mode: MergeMode) {
        let mock = Mock::default();
        let pool = Arc::new(PrivateCachePool::new(mock.clone()));
        let (l_clean, _) = pool.lease_private::<()>();
        let (l_dirty, dirty_raw) = pool.lease_private::<()>();
        let dirty_id = dirty_raw.expect("raw");
        drop(l_clean);
        assert_eq!(
            pool.merge_into(main_cache, MergeMode::Opportunistic),
            MergeOutcome::Merged { flushed_before_epoch: 1 }
        );
        drop(l_dirty);
        assert_eq!(lock(&pool.harvest).len(), 1);
        assert_eq!(lock(&pool.free).len(), 1);

        let (entered_rx, proceed_tx) = mock.install_gate();
        let merger = {
            let pool = Arc::clone(&pool);
            std::thread::spawn(move || pool.merge_into(main_cache, mode))
        };
        entered_rx.recv_timeout(Duration::from_secs(5)).expect("merge entered");

        let (lease_tx, lease_rx) = mpsc::channel();
        let worker = {
            let pool = Arc::clone(&pool);
            std::thread::spawn(move || {
                let (lease, raw) = pool.lease_private::<()>();
                lease_tx.send(raw.expect("clean slot raw")).expect("send");
                drop(lease);
            })
        };
        let leased_raw = lease_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("clean idle slot must not stay locked during merge");
        assert_ne!(leased_raw, dirty_id);
        assert_eq!(lock(&pool.all).len(), 2);

        proceed_tx.send(()).expect("proceed");
        mock.clear_gate();
        assert_eq!(merger.join().expect("merger join"), COMPLETE);
        worker.join().expect("worker join");
    }

    #[test]
    fn clean_idle_slots_are_not_locked_during_merge() {
        assert_clean_slot_unlocked_during_merge(MergeMode::Opportunistic);
        assert_clean_slot_unlocked_during_merge(MergeMode::Final);
    }

    #[test]
    fn continuous_prewarm_flushes_keep_slot_count_within_two_per_worker() {
        const WORKERS: usize = 4;
        let mock = Mock::default();
        let pool = Arc::new(PrivateCachePool::new(mock.clone()));
        let mut leases: Vec<_> = (0..WORKERS).map(|_| pool.lease_private::<()>().0).collect();
        assert_eq!(lock(&pool.all).len(), WORKERS);
        assert_eq!(pool.merge_into(main_cache, MergeMode::Opportunistic), MergeOutcome::Busy);

        for _ in 0..5 {
            for _ in 0..(2 * WORKERS) {
                drop(leases.remove(0));
                leases.push(pool.lease_private::<()>().0);
            }
            assert!(lock(&pool.all).len() <= 2 * WORKERS);

            let (entered_rx, proceed_tx) = mock.install_gate();
            let merger = {
                let pool = Arc::clone(&pool);
                std::thread::spawn(move || pool.merge_into(main_cache, MergeMode::Opportunistic))
            };
            entered_rx.recv_timeout(Duration::from_secs(5)).expect("merge entered");

            for _ in 0..(2 * WORKERS) {
                drop(leases.remove(0));
                leases.push(pool.lease_private::<()>().0);
            }
            assert!(lock(&pool.all).len() <= 2 * WORKERS);

            proceed_tx.send(()).expect("proceed");
            mock.clear_gate();
            assert!(matches!(
                merger.join().expect("merger join"),
                MergeOutcome::Merged { .. }
            ));
            assert!(lock(&pool.all).len() <= 2 * WORKERS);
        }

        drop(leases);
        assert_eq!(pool.merge_into(main_cache, MergeMode::Final), COMPLETE);
        assert!(lock(&pool.all).len() <= 2 * WORKERS);
        assert!(lock(&pool.harvest).is_empty());
        assert_eq!(lock(&pool.free).len(), lock(&pool.all).len());
    }

    #[test]
    fn repeated_merge_failures_do_not_grow_slot_count() {
        const WORKERS: usize = 3;
        let mock = Mock::default();
        let pool = PrivateCachePool::new(mock.clone());
        let mut leases: Vec<_> = (0..WORKERS).map(|_| pool.lease_private::<()>().0).collect();
        assert_eq!(pool.merge_into(main_cache, MergeMode::Opportunistic), MergeOutcome::Busy);

        mock.0.fail_merge.store(true, Ordering::SeqCst);
        for _ in 0..10 {
            for _ in 0..WORKERS {
                drop(leases.remove(0));
                leases.push(pool.lease_private::<()>().0);
            }
            drop(leases.remove(0));
            assert_eq!(pool.merge_into(main_cache, MergeMode::Opportunistic), MergeOutcome::Failed);
            assert_eq!(pool.harvest_before_epoch.load(Ordering::Acquire), 0);
            assert!(lock(&pool.harvest).is_empty());
            assert!(lock(&pool.all).len() <= 2 * WORKERS);
            leases.push(pool.lease_private::<()>().0);
        }

        mock.0.fail_merge.store(false, Ordering::SeqCst);
        drop(leases);
        assert_eq!(pool.merge_into(main_cache, MergeMode::Final), COMPLETE);
        assert!(lock(&pool.all).len() <= 2 * WORKERS);
        assert!(lock(&pool.harvest).is_empty());
        assert_eq!(lock(&pool.free).len(), lock(&pool.all).len());
    }

    #[test]
    fn concurrent_release_during_settled_merge_never_strands_slot_in_harvest() {
        let mock = Mock::default();
        let pool = Arc::new(PrivateCachePool::new(mock.clone()));
        for _ in 0..64 {
            let (lease_a, _) = pool.lease_private::<()>();
            let (lease_b, _) = pool.lease_private::<()>();
            assert_eq!(pool.merge_into(main_cache, MergeMode::Opportunistic), MergeOutcome::Busy);

            let barrier = Arc::new(std::sync::Barrier::new(2));
            let merger = {
                let pool = Arc::clone(&pool);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    pool.merge_into(main_cache, MergeMode::Final)
                })
            };
            barrier.wait();
            drop(lease_a);
            drop(lease_b);
            assert_eq!(merger.join().expect("merger join"), COMPLETE);
            assert_eq!(pool.harvest_before_epoch.load(Ordering::Acquire), 0);
            assert!(lock(&pool.harvest).is_empty());
            assert_eq!(lock(&pool.all).len(), 2);
            assert_eq!(lock(&pool.free).len(), lock(&pool.all).len());
        }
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

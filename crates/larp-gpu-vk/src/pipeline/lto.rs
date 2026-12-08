use std::sync::mpsc::{Receiver, SyncSender};
use std::thread::JoinHandle;

use super::binary_store::{StoredRequest, create_graphics_stored};
use super::*;

pub(super) const LTO_QUEUE_CAP: usize = 512;

pub(super) struct LtoJob {
    pub(super) id: PipelineId,
    pub(super) libs: Vec<Arc<GplLib>>,
    pub(super) layout: vk::PipelineLayout,
}

pub(super) struct RetiredLtoQueue {
    generation: AtomicU64,
    pending: Mutex<Vec<(vk::Pipeline, u64)>>,
}

impl RetiredLtoQueue {
    pub(super) fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            pending: Mutex::new(Vec::new()),
        }
    }

    pub(super) fn current_gen(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub(super) fn retire(&self, pipe: vk::Pipeline) -> u64 {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let generation = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        pending.push((pipe, generation));
        generation
    }

    pub(super) fn drain_up_to(&self, safe_gen: u64) -> Vec<vk::Pipeline> {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        pending.retain(|&(pipe, generation)| {
            if generation <= safe_gen {
                out.push(pipe);
                false
            } else {
                true
            }
        });
        out
    }

    pub(super) fn drain_all(&self) -> Vec<vk::Pipeline> {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *pending).into_iter().map(|(p, _)| p).collect()
    }
}

pub(super) struct LtoWorker {
    tx: Mutex<Option<SyncSender<LtoJob>>>,
    threads: Mutex<Vec<JoinHandle<()>>>,
    stop: Arc<AtomicBool>,
}

impl LtoWorker {
    pub(super) fn disabled() -> Self {
        Self {
            tx: Mutex::new(None),
            threads: Mutex::new(Vec::new()),
            stop: Arc::new(AtomicBool::new(true)),
        }
    }

    pub(super) fn start(
        device: Arc<VkDevice>,
        binary_store: Arc<OnceLock<PipelineBinaryStore>>,
        table: Arc<HandleTable<PipelineEntry>>,
        stats: Arc<PipelineStats>,
        retired_lto: Arc<RetiredLtoQueue>,
    ) -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let workers = lto_worker_count(cpus);
        tracing::info!(workers, queue_cap = LTO_QUEUE_CAP, "Vulkan GPL LTO worker started");
        Self::spawn(workers, LTO_QUEUE_CAP, move |job| {
            link_lto(&device, binary_store.get(), &table, &stats, &retired_lto, job)
        })
    }

    fn spawn(workers: usize, cap: usize, run: impl Fn(LtoJob) + Send + Sync + 'static) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<LtoJob>(cap);
        let rx = Arc::new(Mutex::new(rx));
        let run = Arc::new(run);
        let stop = Arc::new(AtomicBool::new(false));
        let mut threads = Vec::with_capacity(workers);
        for i in 0..workers {
            let rx = Arc::clone(&rx);
            let run = Arc::clone(&run);
            let stop = Arc::clone(&stop);
            let spawned = std::thread::Builder::new()
                .name(format!("larp-vk-lto-{i}"))
                .spawn(move || worker_loop(&rx, &stop, &*run));
            match spawned {
                Ok(handle) => threads.push(handle),
                Err(e) => tracing::warn!(error = %e, "failed to spawn Vulkan LTO worker thread"),
            }
        }
        if threads.is_empty() {
            return Self::disabled();
        }
        Self {
            tx: Mutex::new(Some(tx)),
            threads: Mutex::new(threads),
            stop,
        }
    }

    pub(super) fn try_enqueue(&self, job: LtoJob) -> bool {
        match self.tx.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            Some(tx) => tx.try_send(job).is_ok(),
            None => false,
        }
    }

    pub(super) fn shutdown(&self) {
        self.stop.store(true, Ordering::Release);
        self.tx.lock().unwrap_or_else(|e| e.into_inner()).take();
        let threads = std::mem::take(&mut *self.threads.lock().unwrap_or_else(|e| e.into_inner()));
        for handle in threads {
            let _ = handle.join();
        }
    }
}

fn worker_loop(rx: &Mutex<Receiver<LtoJob>>, stop: &AtomicBool, run: &(impl Fn(LtoJob) + ?Sized)) {
    lower_thread_priority();
    loop {
        let next = rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
        let Ok(job) = next else {
            break;
        };
        if stop.load(Ordering::Acquire) {
            break;
        }
        run(job);
    }
}

#[cfg(target_os = "linux")]
fn lower_thread_priority() {
    unsafe {
        let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
        libc::setpriority(libc::PRIO_PROCESS, tid, 10);
    }
}

#[cfg(not(target_os = "linux"))]
fn lower_thread_priority() {}

fn link_lto(
    device: &VkDevice,
    binary_store: Option<&PipelineBinaryStore>,
    table: &HandleTable<PipelineEntry>,
    stats: &PipelineStats,
    retired_lto: &RetiredLtoQueue,
    job: LtoJob,
) {
    if table.with(job.id, pipeline_id_parts, |_| ()).is_none() {
        return;
    }
    // VUID-VkGraphicsPipelineCreateInfo-flags-06609/06610: every linked library must retain LTO info.
    if !all_libs_retain_lto(&job.libs) {
        finish_without_lto(table, job.id, LTO_INELIGIBLE);
        return;
    }
    let lib_handles: Vec<vk::Pipeline> = job.libs.iter().map(|l| l.pipeline).collect();
    let mut lib_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(&lib_handles);
    let ci = vk::GraphicsPipelineCreateInfo::default()
        .flags(lto_link_flags(device.uses_descriptor_buffer()))
        .layout(job.layout)
        .push_next(&mut lib_info);
    let req = StoredRequest {
        kind: StoredKind::LtoLink,
        op: "gpl lto link",
        probing: false,
        acquire_slot: None,
    };
    // Null cache: keeps the background link off the PrivateCachePool locks.
    let res = create_graphics_stored(device, binary_store, req, &ci, || {
        ((), vk::PipelineCache::null())
    });
    let err = match res {
        Ok(new_pipe) => {
            match install_lto(table, job.id, new_pipe.as_raw(), retired_lto) {
                Ok(()) => {
                    stats.lto_swapped.fetch_add(1, Ordering::Relaxed);
                }
                Err(raw) => unsafe {
                    device.raw.destroy_pipeline(vk::Pipeline::from_raw(raw), None);
                },
            }
            return;
        }
        Err(err) => err,
    };
    finish_without_lto(table, job.id, LTO_FAILED);
    stats.lto_failed.fetch_add(1, Ordering::Relaxed);
    tracing::debug!(error = %err, pipeline = job.id.index(), "Vulkan GPL LTO link failed");
}

pub(super) fn lto_worker_count(cpus: usize) -> usize {
    if cpus >= 16 { 2 } else { 1 }
}

pub(super) fn try_claim(state: &AtomicU8) -> bool {
    state
        .compare_exchange(LTO_PENDING, LTO_QUEUED, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
}

fn finish_without_lto(table: &HandleTable<PipelineEntry>, id: PipelineId, state: u8) {
    let dropped_libs = table.with(id, pipeline_id_parts, |entry| {
        entry.lto.store(state, Ordering::Release);
        std::mem::take(&mut *entry.gpl_libs.lock().unwrap_or_else(|e| e.into_inner()))
    });
    drop(dropped_libs);
}

pub(super) fn install_lto(
    table: &HandleTable<PipelineEntry>,
    id: PipelineId,
    new_raw: u64,
    retired_lto: &RetiredLtoQueue,
) -> Result<(), u64> {
    let (old, dropped_libs) = table
        .with(id, pipeline_id_parts, |entry| {
            let old = entry.pipeline.swap(new_raw, Ordering::AcqRel);
            entry.lto.store(LTO_DONE, Ordering::Release);
            let dropped_libs =
                std::mem::take(&mut *entry.gpl_libs.lock().unwrap_or_else(|e| e.into_inner()));
            (old, dropped_libs)
        })
        .ok_or(new_raw)?;
    // retire() bumps the generation after the swap, so any recording at or past that gen binds new_raw.
    if old != 0 {
        retired_lto.retire(vk::Pipeline::from_raw(old));
    }
    drop(dropped_libs);
    Ok(())
}

impl PipelineManager {
    pub fn get_pipeline_for_bind(&self, id: PipelineId) -> Option<PipelineBindingInfo> {
        let (info, lto_job, dropped_libs) = self.pipelines.with(id, pipeline_id_parts, |entry| {
            let mut lto_job = None;
            let mut dropped_libs = Vec::new();
            if entry.lto.load(Ordering::Relaxed) == LTO_PENDING && try_claim(&entry.lto) {
                let mut libs = entry.gpl_libs.lock().unwrap_or_else(|e| e.into_inner());
                if all_libs_retain_lto(&libs) {
                    lto_job = Some(LtoJob {
                        id,
                        libs: libs.clone(),
                        layout: entry.layout,
                    });
                } else {
                    entry.lto.store(LTO_INELIGIBLE, Ordering::Release);
                    dropped_libs = std::mem::take(&mut *libs);
                }
            }
            (entry.binding_info(), lto_job, dropped_libs)
        })?;
        drop(dropped_libs);
        if let Some(job) = lto_job {
            if self.lto.try_enqueue(job) {
                self.stats.lto_queued.fetch_add(1, Ordering::Relaxed);
            } else {
                self.pipelines.with(id, pipeline_id_parts, |e| {
                    let _ = e.lto.compare_exchange(
                        LTO_QUEUED,
                        LTO_PENDING,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                });
                self.stats.lto_dropped_full.fetch_add(1, Ordering::Relaxed);
            }
        }
        Some(info)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc::channel;

    use super::*;

    fn entry(raw: u64, lto: u8) -> PipelineEntry {
        PipelineEntry {
            pipeline: AtomicU64::new(raw),
            layout: vk::PipelineLayout::null(),
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            set1: None,
            set2: None,
            is_mesh: false,
            strip_cut: IndexStripCut::Disabled,
            dyn_state: None,
            owned: None,
            retired: Mutex::new(Vec::new()),
            gpl_libs: Mutex::new(Vec::new()),
            lto: AtomicU8::new(lto),
        }
    }

    fn job(index: u32) -> LtoJob {
        LtoJob {
            id: make_pipeline_id(index, 1),
            libs: Vec::new(),
            layout: vk::PipelineLayout::null(),
        }
    }

    fn retired_raw(e: &PipelineEntry) -> Vec<u64> {
        e.retired
            .lock()
            .unwrap()
            .iter()
            .map(|p| p.as_raw())
            .collect()
    }

    #[test]
    fn try_claim_allows_only_one_winner_across_threads() {
        for _ in 0..64 {
            let state = AtomicU8::new(LTO_PENDING);
            let barrier = Barrier::new(8);
            let winners = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..8 {
                    s.spawn(|| {
                        barrier.wait();
                        if try_claim(&state) {
                            winners.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
            });
            assert_eq!(winners.load(Ordering::Relaxed), 1);
            assert_eq!(state.load(Ordering::Acquire), LTO_QUEUED);
        }
    }

    #[test]
    fn try_claim_rejects_ineligible_and_terminal_states() {
        for s in [LTO_INELIGIBLE, LTO_QUEUED, LTO_DONE, LTO_FAILED] {
            let state = AtomicU8::new(s);
            assert!(!try_claim(&state), "state {s} must not be claimable");
            assert_eq!(state.load(Ordering::Acquire), s);
        }
    }

    #[test]
    fn install_lto_swaps_live_entry_and_queues_old_by_generation() {
        let table = HandleTable::<PipelineEntry>::new();
        let q = RetiredLtoQueue::new();
        let id = table.insert(make_pipeline_id, entry(100, LTO_QUEUED));
        let before = q.current_gen();
        assert_eq!(install_lto(&table, id, 200, &q), Ok(()));
        let swap_gen = q.current_gen();
        assert_eq!(swap_gen, before + 1);
        table
            .with(id, pipeline_id_parts, |e| {
                assert_eq!(e.pipeline.load(Ordering::Acquire), 200);
                assert!(retired_raw(e).is_empty());
                assert!(e.gpl_libs.lock().unwrap().is_empty());
                assert_eq!(e.lto.load(Ordering::Acquire), LTO_DONE);
            })
            .expect("entry present");
        assert!(q.drain_up_to(swap_gen - 1).is_empty());
        assert_eq!(q.drain_up_to(swap_gen), vec![vk::Pipeline::from_raw(100)]);
        assert!(q.drain_all().is_empty());
    }

    #[test]
    fn install_lto_over_null_pipeline_queues_nothing() {
        let table = HandleTable::<PipelineEntry>::new();
        let q = RetiredLtoQueue::new();
        let id = table.insert(make_pipeline_id, entry(0, LTO_QUEUED));
        assert_eq!(install_lto(&table, id, 200, &q), Ok(()));
        assert_eq!(q.current_gen(), 0);
        assert!(q.drain_all().is_empty());
    }

    #[test]
    fn install_lto_returns_err_for_removed_or_reused_slot() {
        let table = HandleTable::<PipelineEntry>::new();
        let q = RetiredLtoQueue::new();
        let id = table.insert(make_pipeline_id, entry(100, LTO_QUEUED));
        assert!(table.remove(id, pipeline_id_parts).is_some());
        assert_eq!(install_lto(&table, id, 200, &q), Err(200));

        let reused = table.insert(make_pipeline_id, entry(300, LTO_PENDING));
        assert_eq!(reused.index(), id.index());
        assert_ne!(reused.generation(), id.generation());
        assert_eq!(install_lto(&table, id, 200, &q), Err(200));
        table
            .with(reused, pipeline_id_parts, |e| {
                assert_eq!(e.pipeline.load(Ordering::Acquire), 300);
                assert!(retired_raw(e).is_empty());
                assert_eq!(e.lto.load(Ordering::Acquire), LTO_PENDING);
            })
            .expect("reused entry present");
        assert_eq!(q.current_gen(), 0);
        assert!(q.drain_all().is_empty());
    }

    #[test]
    fn finish_without_lto_sets_terminal_state_and_ignores_stale_id() {
        let table = HandleTable::<PipelineEntry>::new();
        for state in [LTO_INELIGIBLE, LTO_FAILED] {
            let id = table.insert(make_pipeline_id, entry(100, LTO_QUEUED));
            finish_without_lto(&table, id, state);
            table
                .with(id, pipeline_id_parts, |e| {
                    assert_eq!(e.lto.load(Ordering::Acquire), state);
                    assert!(e.gpl_libs.lock().unwrap().is_empty());
                    assert_eq!(e.pipeline.load(Ordering::Acquire), 100);
                })
                .expect("entry present");
            assert!(table.remove(id, pipeline_id_parts).is_some());
            finish_without_lto(&table, id, state);
        }
    }

    #[test]
    fn retired_queue_gen_advances_and_drains_by_safe_gen() {
        let q = RetiredLtoQueue::new();
        assert_eq!(q.current_gen(), 0);
        assert!(q.drain_up_to(u64::MAX).is_empty());
        assert_eq!(q.retire(vk::Pipeline::from_raw(1)), 1);
        assert_eq!(q.retire(vk::Pipeline::from_raw(2)), 2);
        assert_eq!(q.retire(vk::Pipeline::from_raw(3)), 3);
        assert_eq!(q.current_gen(), 3);
        assert!(q.drain_up_to(0).is_empty());
        assert_eq!(q.drain_up_to(2), vec![vk::Pipeline::from_raw(1), vk::Pipeline::from_raw(2)]);
        assert_eq!(q.drain_up_to(2), Vec::<vk::Pipeline>::new());
        assert_eq!(q.drain_all(), vec![vk::Pipeline::from_raw(3)]);
        assert!(q.drain_all().is_empty());
        assert_eq!(q.current_gen(), 3);
    }

    #[test]
    fn lto_worker_count_scales_at_16_cpus() {
        for cpus in 1..16 {
            assert_eq!(lto_worker_count(cpus), 1, "cpus={cpus}");
        }
        for cpus in 16..=64 {
            assert_eq!(lto_worker_count(cpus), 2, "cpus={cpus}");
        }
    }

    #[test]
    fn disabled_worker_rejects_enqueue_and_shutdown_is_clean() {
        let worker = LtoWorker::disabled();
        assert!(worker.stop.load(Ordering::Acquire));
        assert!(!worker.try_enqueue(job(0)));
        worker.shutdown();
        worker.shutdown();
        assert!(!worker.try_enqueue(job(0)));
    }

    #[test]
    fn worker_runs_jobs_and_idle_threads_join_on_shutdown() {
        let (done_tx, done_rx) = channel::<u32>();
        let done_tx = Mutex::new(done_tx);
        let worker = LtoWorker::spawn(2, 8, move |j| {
            done_tx.lock().unwrap().send(pipeline_id_parts(j.id).0).unwrap();
        });
        assert_eq!(worker.threads.lock().unwrap().len(), 2);
        for i in 0..4 {
            assert!(worker.try_enqueue(job(i)));
        }
        let mut seen: Vec<u32> = (0..4).map(|_| done_rx.recv().unwrap()).collect();
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1, 2, 3]);
        worker.shutdown();
        assert!(worker.threads.lock().unwrap().is_empty());
        assert!(!worker.try_enqueue(job(9)));
    }

    #[test]
    fn stop_drops_queued_jobs_and_full_queue_rejects() {
        let (started_tx, started_rx) = channel::<()>();
        let (release_tx, release_rx) = channel::<()>();
        let ran = Arc::new(AtomicUsize::new(0));
        let ran_in = Arc::clone(&ran);
        let gate = Mutex::new((started_tx, release_rx));
        let worker = LtoWorker::spawn(1, 2, move |_| {
            ran_in.fetch_add(1, Ordering::AcqRel);
            let g = gate.lock().unwrap();
            g.0.send(()).unwrap();
            g.1.recv().unwrap();
        });
        assert!(worker.try_enqueue(job(0)));
        started_rx.recv().unwrap();
        assert!(worker.try_enqueue(job(1)));
        assert!(worker.try_enqueue(job(2)));
        assert!(!worker.try_enqueue(job(3)), "queue at cap must reject");
        worker.stop.store(true, Ordering::Release);
        release_tx.send(()).unwrap();
        worker.shutdown();
        assert_eq!(ran.load(Ordering::Acquire), 1);
        assert!(worker.threads.lock().unwrap().is_empty());
    }
}

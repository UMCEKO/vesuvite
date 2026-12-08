use std::sync::mpsc::{Receiver, SyncSender};
use std::thread::JoinHandle;

use super::*;

pub(super) const LTO_QUEUE_CAP: usize = 512;

pub(super) struct LtoJob {
    pub(super) id: PipelineId,
    pub(super) libs: Vec<Arc<GplLib>>,
    pub(super) layout: vk::PipelineLayout,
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
        table: Arc<HandleTable<PipelineEntry>>,
        stats: Arc<PipelineStats>,
    ) -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let workers = lto_worker_count(cpus);
        tracing::info!(workers, queue_cap = LTO_QUEUE_CAP, "Vulkan GPL LTO worker started");
        Self::spawn(workers, LTO_QUEUE_CAP, move |job| {
            link_lto(&device, &table, &stats, job)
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

fn link_lto(device: &VkDevice, table: &HandleTable<PipelineEntry>, stats: &PipelineStats, job: LtoJob) {
    if table.with(job.id, pipeline_id_parts, |_| ()).is_none() {
        return;
    }
    let lib_handles: Vec<vk::Pipeline> = job.libs.iter().map(|l| l.pipeline).collect();
    let mut lib_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(&lib_handles);
    let ci = vk::GraphicsPipelineCreateInfo::default()
        .flags(lto_link_flags(device.uses_descriptor_buffer()))
        .layout(job.layout)
        .push_next(&mut lib_info);
    // Null cache: keeps the background link off the PrivateCachePool locks.
    let res = unsafe {
        device
            .raw
            .create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None)
    };
    let err = match res {
        Ok(pipes) => match pipes.first().copied().filter(|p| *p != vk::Pipeline::null()) {
            Some(new_pipe) => {
                match install_lto(table, job.id, new_pipe.as_raw()) {
                    Ok(()) => {
                        stats.lto_swapped.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(raw) => unsafe {
                        device.raw.destroy_pipeline(vk::Pipeline::from_raw(raw), None);
                    },
                }
                return;
            }
            None => vk::Result::ERROR_UNKNOWN,
        },
        Err((_, err)) => err,
    };
    table.with(job.id, pipeline_id_parts, |e| {
        e.lto.store(LTO_FAILED, Ordering::Release);
    });
    stats.lto_failed.fetch_add(1, Ordering::Relaxed);
    tracing::debug!(error = ?err, pipeline = job.id.index(), "Vulkan GPL LTO link failed");
}

pub(super) fn lto_worker_count(cpus: usize) -> usize {
    if cpus >= 16 { 2 } else { 1 }
}

pub(super) fn try_claim(state: &AtomicU8) -> bool {
    state
        .compare_exchange(LTO_PENDING, LTO_QUEUED, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
}

pub(super) fn install_lto(
    table: &HandleTable<PipelineEntry>,
    id: PipelineId,
    new_raw: u64,
) -> Result<(), u64> {
    table
        .with(id, pipeline_id_parts, |entry| {
            let old = entry.pipeline.swap(new_raw, Ordering::AcqRel);
            entry
                .retired
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(vk::Pipeline::from_raw(old));
            entry.lto.store(LTO_DONE, Ordering::Release);
        })
        .ok_or(new_raw)
}

impl PipelineManager {
    pub fn get_pipeline_for_bind(&self, id: PipelineId) -> Option<PipelineBindingInfo> {
        let (info, lto_job) = self.pipelines.with(id, pipeline_id_parts, |entry| {
            let lto_job = (entry.lto.load(Ordering::Relaxed) == LTO_PENDING
                && try_claim(&entry.lto))
            .then(|| LtoJob {
                id,
                libs: entry.gpl_libs.clone(),
                layout: entry.layout,
            });
            (entry.binding_info(), lto_job)
        })?;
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
            gpl_libs: Vec::new(),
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
    fn install_lto_swaps_live_entry_and_retires_old() {
        let table = HandleTable::<PipelineEntry>::new();
        let id = table.insert(make_pipeline_id, entry(100, LTO_QUEUED));
        assert_eq!(install_lto(&table, id, 200), Ok(()));
        table
            .with(id, pipeline_id_parts, |e| {
                assert_eq!(e.pipeline.load(Ordering::Acquire), 200);
                assert_eq!(retired_raw(e), vec![100]);
                assert_eq!(e.lto.load(Ordering::Acquire), LTO_DONE);
            })
            .expect("entry present");
    }

    #[test]
    fn install_lto_returns_err_for_removed_or_reused_slot() {
        let table = HandleTable::<PipelineEntry>::new();
        let id = table.insert(make_pipeline_id, entry(100, LTO_QUEUED));
        assert!(table.remove(id, pipeline_id_parts).is_some());
        assert_eq!(install_lto(&table, id, 200), Err(200));

        let reused = table.insert(make_pipeline_id, entry(300, LTO_PENDING));
        assert_eq!(reused.index(), id.index());
        assert_ne!(reused.generation(), id.generation());
        assert_eq!(install_lto(&table, id, 200), Err(200));
        table
            .with(reused, pipeline_id_parts, |e| {
                assert_eq!(e.pipeline.load(Ordering::Acquire), 300);
                assert!(retired_raw(e).is_empty());
                assert_eq!(e.lto.load(Ordering::Acquire), LTO_PENDING);
            })
            .expect("reused entry present");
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

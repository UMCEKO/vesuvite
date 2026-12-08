#[allow(unused_imports)]
use super::*;

/// What the writer is given.
pub(super) enum Job {
    /// An entry: written unless one is there already, or over it
    /// (`replace`: the one there was refused or damaged).
    #[cfg(windows)]
    Entry { dir: PathBuf, pending: Arc<Pending>, name: String, blob: Arc<[u8]>, replace: bool },
    /// The list of the title's creations, and the counts' line after it.
    Created,
}

/// Publishes the blob for this process and, when scoped, for later runs.
#[cfg(windows)]
pub(super) fn keep(store: &Store, name: &str, blob: Arc<[u8]>, replace: bool) {
    let mut pending = store.pending.lock().unwrap_or_else(|e| e.into_inner());
    pending.insert(name.to_owned(), blob.clone());
    let Some(dir) = &store.entries else { return };
    COUNTS.queue_peak.fetch_max(COUNTS.queue.fetch_add(1, Relaxed) + 1, Relaxed);
    if !send(Job::Entry {
        dir: dir.clone(),
        pending: store.pending.clone(),
        name: name.to_owned(),
        blob,
        replace,
    }) {
        pending.remove(name);
        COUNTS.queue.fetch_sub(1, Relaxed);
    }
}

/// The entries given to the writer and not written yet.
pub(crate) fn queued_writes() -> u64 {
    COUNTS.queue.load(Relaxed)
}

/// Removes a completed job's blob if a later job has not replaced it.
#[cfg(windows)]
pub(super) fn forget(pending: &Pending, name: &str, blob: &Arc<[u8]>) {
    let mut pending = pending.lock().unwrap_or_else(|e| e.into_inner());
    if pending.get(name).is_some_and(|entry| Arc::ptr_eq(entry, blob)) {
        pending.remove(name);
    }
    COUNTS.queue.fetch_sub(1, Relaxed);
}

pub(super) fn send(job: Job) -> bool {
    static WRITER: OnceLock<Option<Mutex<Sender<Job>>>> = OnceLock::new();
    let writer = WRITER.get_or_init(|| {
        let (sender, jobs) = channel::<Job>();
        let spawned = std::thread::Builder::new().name("larp-pipeline-blobs".into()).spawn(move || {
            #[cfg(windows)]
            unsafe {
                use windows::Win32::System::Threading::*;
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }
            #[cfg(target_os = "linux")]
            crate::os::set_below_normal_priority();
            for job in jobs {
                match job {
                    #[cfg(windows)]
                    Job::Entry { dir, pending, name, blob, replace } => {
                        write(&dir, &name, &blob, replace);
                        forget(&pending, &name, &blob);
                    }
                    Job::Created => {
                        #[cfg(target_os = "linux")]
                        CREATED_QUEUED.store(false, std::sync::atomic::Ordering::Release);
                        save_created();
                        #[cfg(target_os = "linux")]
                        flush_opportunistic();
                        say("a save of the list");
                    }
                }
            }
        });
        match spawned {
            Ok(_) => Some(Mutex::new(sender)),
            Err(e) => {
                tracing::warn!(error = %e, "pipeline blobs: no thread to write them, pipelines are not kept");
                None
            }
        }
    });
    writer
        .as_ref()
        .is_some_and(|sender| sender.lock().unwrap_or_else(|e| e.into_inner()).send(job).is_ok())
}

/// Writes the entry named `name` (the writer's thread): to a temporary
/// name beside it, renamed over it when whole.
#[cfg(windows)]
pub(super) fn write(dir: &Path, name: &str, blob: &[u8], replace: bool) {
    let _zone = larp_tracy::zone!("pipeline blob: write");
    let path = path_of(dir, name);
    if !replace && path.is_file() {
        return;
    }
    let began = Instant::now();
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let written = path
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| {
            use std::io::Write;
            let mut file = std::fs::File::create(&tmp)?;
            file.write_all(&header(blob))?;
            file.write_all(blob)
        })
        .and_then(|()| std::fs::rename(&tmp, &path));
    COUNTS.write.add(began.elapsed());
    match written {
        Ok(()) => {
            COUNTS.written.fetch_add(1, Relaxed);
            COUNTS.written_bytes.fetch_add((HEADER + blob.len()) as u64, Relaxed);
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            if COUNTS.write_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, path = %path.display(), "pipeline blobs: an entry was not written");
            }
        }
    }
}

pub(super) static SAVE_LAST: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
pub(super) static SAVE_WRITTEN: AtomicU64 = AtomicU64::new(0);

/// Called once a second by the host's sweep: at most
/// every 20 s, when the title created pipelines the list lacks or
/// entries were written since the last time, the writer appends to the
/// list and says the counts.
#[cfg(windows)]
pub(crate) fn save_soon() {
    let interval_ms: u64 = 20_000;
    let now = crate::host::now_ms();
    let prev = SAVE_LAST.load(Relaxed);
    if now < prev + interval_ms {
        return;
    }
    let written = COUNTS.written.load(Relaxed);
    if !super::super::created::waiting() && SAVE_WRITTEN.load(Relaxed) == written {
        return;
    }
    if SAVE_LAST.compare_exchange(prev, now, Relaxed, Relaxed).is_err() {
        return;
    }
    SAVE_WRITTEN.store(written, Relaxed);
    send(Job::Created);
}

#[cfg(target_os = "linux")]
static CREATED_QUEUED: AtomicBool = AtomicBool::new(false);
#[cfg(target_os = "linux")]
static FLUSH_LAST_MS: AtomicU64 = AtomicU64::new(0);
#[cfg(target_os = "linux")]
static FLUSH_MADE: AtomicU64 = AtomicU64::new(0);

/// Whether the Linux writer should flush the Vulkan pipeline cache now.
#[cfg(target_os = "linux")]
pub(super) fn linux_flush_due(now_ms: u64, last_ms: u64, made_since: u64, bulk: bool, last_flush_ms: u64) -> bool {
    if made_since == 0 {
        return false;
    }
    let elapsed = now_ms.saturating_sub(last_ms);
    if !bulk {
        return elapsed >= 60_000;
    }
    elapsed >= 300_000 || (made_since >= 100 && elapsed >= 30_000_u64.max(last_flush_ms.saturating_mul(20)))
}

#[cfg(target_os = "linux")]
fn queue_created() {
    use std::sync::atomic::Ordering::{AcqRel, Release};
    if !CREATED_QUEUED.swap(true, AcqRel) && !send(Job::Created) {
        CREATED_QUEUED.store(false, Release);
    }
}

#[cfg(target_os = "linux")]
fn flush_opportunistic() {
    let made = MADE.load(Relaxed);
    match flush_linux_cache(false) {
        larp_gpu_abi::PipelineCacheFlush::Complete => {
            FLUSH_MADE.store(made, Relaxed);
            FLUSH_LAST_MS.store(crate::host::now_ms(), Relaxed);
        }
        larp_gpu_abi::PipelineCacheFlush::Partial { .. } | larp_gpu_abi::PipelineCacheFlush::Skipped => {
            FLUSH_LAST_MS.store(crate::host::now_ms(), Relaxed);
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn save_soon() {
    let bulk = super::super::make::is_bulk_warming();
    let now = crate::host::now_ms();
    let made_since = MADE.load(Relaxed).saturating_sub(FLUSH_MADE.load(Relaxed));
    let flush_due = linux_flush_due(now, FLUSH_LAST_MS.load(Relaxed), made_since, bulk, last_flush_ms());
    let list_interval_ms: u64 = if bulk { 300_000 } else { 60_000 };
    let prev = SAVE_LAST.load(Relaxed);
    let list_due = super::super::created::waiting() && now >= prev + list_interval_ms;
    if !flush_due && !list_due {
        return;
    }
    if SAVE_LAST.compare_exchange(prev, now, Relaxed, Relaxed).is_err() {
        return;
    }
    queue_created();
}

#[cfg(target_os = "linux")]
pub(crate) fn flush_now_async() {
    SAVE_LAST.store(crate::host::now_ms(), Relaxed);
    queue_created();
}

/// At the end (`end_title`): waits up to 2 s for the
/// writer's queue to be written, then says the counts.
pub(crate) fn end() {
    let began = Instant::now();
    while COUNTS.queue.load(Relaxed) > 0 && began.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(10));
    }
    #[cfg(target_os = "linux")]
    let _ = flush_linux_cache(true);
    say("the end");
}

/// The counts' line, said `at` a save of the list, the end, or the
/// diagnostics report.
pub(super) fn say(at: &str) {
    let refused = {
        let refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
        let n: u64 = refused.values().sum();
        let codes: Vec<String> = refused.iter().map(|(code, n)| format!("{n} with {:#x}", *code as u32)).collect();
        if codes.is_empty() { "0".to_owned() } else { format!("{n} ({})", codes.join(", ")) }
    };
    let by_kind = |timed: &[Timed; 3]| {
        KINDS.iter().zip(timed).map(|(kind, t)| format!("{kind} {}", t.text())).collect::<Vec<_>>().join("; ")
    };
    let blob_mb = KINDS
        .iter()
        .zip(&COUNTS.blob_bytes)
        .map(|(kind, b)| format!("{kind} {:.0}", b.load(Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join("; ");
    let loaded: u64 = COUNTS.with_blob.iter().map(Timed::n).sum();
    let made: u64 = COUNTS.without.iter().map(Timed::n).sum();
    tracing::debug!(
        at,
        loaded_with_blob = loaded,
        made_without = made,
        no_entry = COUNTS.absent.load(Relaxed),
        damaged = COUNTS.damaged.load(Relaxed),
        refused = %refused,
        written = COUNTS.written.load(Relaxed),
        written_mb = format_args!("{:.1}", COUNTS.written_bytes.load(Relaxed) as f64 / 1e6),
        write_failed = COUNTS.write_failed.load(Relaxed),
        no_blob_from_host = COUNTS.blob_failed.load(Relaxed),
        queue_now = COUNTS.queue.load(Relaxed),
        queue_peak = COUNTS.queue_peak.load(Relaxed),
        writes = %COUNTS.write.text(),
        get_cached_blob = %COUNTS.get_blob.text(),
        reads = %COUNTS.read.text(),
        create_with_blob = %by_kind(&COUNTS.with_blob),
        create_without = %by_kind(&COUNTS.without),
        blob_mb = %blob_mb,
        "pipeline blobs since the start: pipelines created with their blob and made without one (no entry \
         on disk, a damaged entry, or a blob the host refused, by result code), entries written by the writer \
         thread and their MB, its queue now and at most, and the times: writes, GetCachedBlob, reads, creation \
         with a blob and without by kind, and the MB of the blobs created with by kind"
    );
}

/// The diagnostics report's line (`copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    say("the diagnostics report");
}

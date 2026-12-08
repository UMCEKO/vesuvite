#[allow(unused_imports)]
use super::*;

// The snapshots of a submission's shader-written ranges, and the compare
// that finds what the shaders wrote, run on several threads across ranges.
//
// Both ran range by range on the submitting thread, a range on several
// threads only if it was 16 MiB or more. The ranges left on the CPU's side
// since the big buffers went to the card are small and many: in one run,
// 7,024 declared ranges a frame, 375 MB of them compared after the card
// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
// and 35 ms of comparing, one thread, bound by one core's memory speed.
//
// So a submission's snapshots are noted as it is prepared
// and taken together when its refreshes are done, just before it goes to
// the card ([`take_snapshots`]), and the compares of everything declared
// run together after the card ([`find_all`]), both cut into pieces of
// work of about 1 MiB for a few threads that are kept ([`wide`]). The
// bytes taken and the bytes compared are the same ones: a range's bytes
// cannot change between the moment it is declared and the end of the
// preparing (a declared range is left alone by every refresh, the title's
// own copies write title memory and not the copy, and the card runs the
// lists only afterwards).

pub(super) type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`]: what they are to do, a batch to each call
/// of it, and the word that there is something.
pub(super) struct Workers {
    pub(super) jobs: Mutex<Vec<WideBatch>>,
    pub(super) more: std::sync::Condvar,
}

/// The jobs of one call of [`wide`] not yet taken: the call's number and
/// the jobs.
pub(super) struct WideBatch {
    pub(super) id: u64,
    pub(super) jobs: std::collections::VecDeque<Job>,
}

thread_local! {
    /// This thread's calls of [`wide`] are counted apart ([`wide_behind`]).
    pub(super) static WIDE_BEHIND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The calling thread's calls of [`wide`] are counted apart from the
/// submitting side's ([`WIDE_POOL`]: the thread that lands flights).
pub(crate) fn wide_behind() {
    WIDE_BEHIND.with(|b| b.set(true));
}

/// Since the last frame-rate line, of [`wide`] calls of more than one job:
/// calls of the submitting side and their wall time (microseconds), the
/// time those callers waited for the kept threads after their own jobs;
/// the same for calls from behind ([`wide_behind`]); jobs of another call
/// run by a caller.
pub(super) static WIDE_POOL: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`WIDE_POOL`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn wide_stats() -> [u64; 7] {
    std::array::from_fn(|i| WIDE_POOL[i].swap(0, Ordering::Relaxed))
}

/// The next job: the first batch's; empty batches are let go.
pub(super) fn next_job(batches: &mut Vec<WideBatch>) -> Option<Job> {
    let pick = batches.iter().position(|b| !b.jobs.is_empty())?;
    let job = batches[pick].jobs.pop_front();
    batches.retain(|b| !b.jobs.is_empty());
    job
}

pub(super) fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(Vec::new()),
        more: std::sync::Condvar::new(),
    });
    STARTED.call_once(|| {
        let n = std::thread::available_parallelism().map_or(4, |n| n.get() / 4).clamp(2, 6);
        for i in 0..n {
            let _ = std::thread::Builder::new().name(format!("larp-wide-{i}")).spawn(move || {
                // Off the title's CCD where the host is split (`crate::ccd`),
                // otherwise bound beside the frame's other threads.
                if !crate::ccd::pin_worker_thread_to_background_ccd() {
                    crate::host::frame_thread();
                }
                let workers = WORKERS.get().expect("made above");
                loop {
                    let job = {
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                        loop {
                            if let Some(job) = next_job(&mut jobs) {
                                break job;
                            }
                            jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let _zone = larp_tracy::zone!("refresh job");
                    job();
                }
            });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
pub(super) fn wide(jobs: Vec<Job>) {
    let _zone = larp_tracy::zone!("refreshes spread over threads");
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let id = CALLS.fetch_add(1, Ordering::Relaxed);
    let behind = WIDE_BEHIND.with(|b| b.get());
    let started = std::time::Instant::now();
    let workers = workers();
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let jobs = jobs
            .into_iter()
            .map(|job| {
                let left = left.clone();
                Box::new(move || {
                    job();
                    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                    *n -= 1;
                    if *n == 0 {
                        left.1.notify_all();
                    }
                }) as Job
            })
            .collect();
        queue.push(WideBatch { id, jobs });
    }
    workers.more.notify_all();
    loop {
        let job = {
            let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
            // Whatever is at the head of the line.
            let foreign = queue.iter().position(|b| !b.jobs.is_empty()).is_some_and(|i| queue[i].id != id);
            let job = next_job(&mut queue);
            if foreign && job.is_some() {
                WIDE_POOL[6].fetch_add(1, Ordering::Relaxed);
            }
            job
        };
        match job {
            Some(job) => {
                let _zone = larp_tracy::zone!("refresh job");
                job()
            }
            None => break,
        }
    }
    let ran = started.elapsed();
    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
    let _noted = crate::stall::doing(crate::stall::Doing::WideWait, *n as u64);
    while *n > 0 {
        n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
    }
    drop(n);
    let at = if behind { 3 } else { 0 };
    WIDE_POOL[at].fetch_add(1, Ordering::Relaxed);
    WIDE_POOL[at + 1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    WIDE_POOL[at + 2].fetch_add(started.elapsed().saturating_sub(ran).as_micros() as u64, Ordering::Relaxed);
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// About this many bytes to a piece of work for [`wide`].
pub(super) const WIDE_JOB: usize = 1 << 20;

/// The snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
pub(super) static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// When a submission's refreshes are done and before its lists go to the
/// card: takes the snapshots [`Shadow::writing`] noted.
pub(crate) fn take_snapshots() {
    let _zone = larp_tracy::zone!("snapshots of ranges shaders may write");
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    RACE[6].fetch_add(snaps.len() as u64, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    let _timed = Timed(std::time::Instant::now(), 9);
    #[cfg(feature = "diagnostics")]
    SNAP_STATS[8].fetch_add(1, Ordering::Relaxed);
    wide(copy_jobs(snaps));
}

/// Diagnostics, since the last frame-rate line: refreshes around declared
/// ranges ([`Shadow::update`]) and the gaps they refreshed.
#[cfg(feature = "diagnostics")]
pub(super) static GAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`GAPS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn gaps_stats() -> [u64; 2] {
    std::array::from_fn(|i| GAPS[i].swap(0, Ordering::Relaxed))
}

/// Diagnostics, since the last frame-rate line, of [`Shadow::writing`]:
/// calls (0), declared ranges they found in the copy (1), microseconds
/// waiting for the lock of `pending` (2), of the flights' counts (3), of
/// `before` (4), (5 unused); snapshot buffers made (6) and
/// the microseconds that took (7); [`take_snapshots`] calls (8) and their
/// microseconds (9); bytes noted for snapshots (10); flights' counted
/// ranges the calls found (11); calls that found the snapshot's memory
/// without `before`'s lock (12).
#[cfg(feature = "diagnostics")]
pub(super) static SNAP_STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

/// [`SNAP_STATS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn snap_stats() -> [u64; 13] {
    std::array::from_fn(|i| SNAP_STATS[i].swap(0, Ordering::Relaxed))
}

/// Diagnostics: adds the microseconds since its start to [`SNAP_STATS`]'s
/// slot when dropped.
#[cfg(feature = "diagnostics")]
pub(super) struct Timed(pub(super) std::time::Instant, pub(super) usize);

#[cfg(feature = "diagnostics")]
impl Drop for Timed {
    fn drop(&mut self) {
        SNAP_STATS[self.1].fetch_add(self.0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// `m` locked; with diagnostics, the time spent waiting for it (only when
/// it was held) counted in [`SNAP_STATS`]'s slot `slot`.
pub(super) fn locked<T>(m: &Mutex<T>, slot: usize) -> std::sync::MutexGuard<'_, T> {
    match m.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            #[cfg(feature = "diagnostics")]
            let waiting = std::time::Instant::now();
            let g = m.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            SNAP_STATS[slot].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            #[cfg(not(feature = "diagnostics"))]
            let _ = slot;
            g
        }
    }
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
pub(super) fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

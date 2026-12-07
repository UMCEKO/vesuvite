#[allow(unused_imports)]
use super::*;

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    let started = STARTED.load(Ordering::Acquire);
    if started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    RETIRED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((started, Retired(Box::new(object))));
}

/// Bounded background reaper for release-only GPU objects (upload buffers,
/// shadow Arcs) whose `Drop` performs only COM `Release()` / memory free —
/// never completion side effects such as `rt::Remake`.
pub(super) type ReleaseEntry = (u64, usize, Box<dyn std::any::Any + Send>);
pub(super) static RETIRED_RELEASE: Mutex<Vec<ReleaseEntry>> = Mutex::new(Vec::new());
/// Approximate upload bytes currently queued in `larp-reaper`; batches that
/// would push retained memory over `REAPER_BYTE_BUDGET` drop inline instead.
pub(super) static REAPER_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(super) const REAPER_BYTE_BUDGET: usize = 64 * 1024 * 1024;

pub(crate) fn retire_release<T: Send + 'static>(bytes: usize, object: T) {
    let started = STARTED.load(Ordering::Acquire);
    if started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    RETIRED_RELEASE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((started, bytes, Box::new(object)));
}

pub(super) fn reaper_tx() -> Option<&'static std::sync::mpsc::SyncSender<(usize, Vec<ReleaseEntry>)>> {
    static TX: OnceLock<Option<std::sync::mpsc::SyncSender<(usize, Vec<ReleaseEntry>)>>> =
        OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, Vec<ReleaseEntry>)>(64);
        std::thread::Builder::new()
            .name("larp-reaper".into())
            .spawn(move || {
                #[cfg(windows)]
                unsafe {
                    use windows::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                    };
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                while let Ok((bytes, batch)) = rx.recv() {
                    drop(batch);
                    if bytes != 0 {
                        REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
                    }
                }
            })
            .ok()
            .map(|_| tx)
    })
    .as_ref()
}

/// Drops what waited for submissions up to `finished`.
/// `RETIRED` (which may hold completion actions like `rt::Remake`) is always
/// dropped synchronously before returning; `RETIRED_RELEASE` (release-only COM
/// uploads/shadows) is handed to the bounded `larp-reaper` worker when enabled
/// and within `REAPER_BYTE_BUDGET`, falling back to inline drop otherwise.
pub(super) fn bury(finished: u64) {
    let done: Vec<(u64, Retired)> = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        if retired.is_empty() {
            Vec::new()
        } else {
            let (done, keep) = std::mem::take(&mut *retired)
                .into_iter()
                .partition(|(at, _)| *at <= finished);
            *retired = keep;
            done
        }
    };
    drop(done);
    let release_done: Vec<ReleaseEntry> = {
        let mut retired = RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
        if retired.is_empty() {
            return;
        }
        let (done, keep) = std::mem::take(&mut *retired)
            .into_iter()
            .partition(|(at, ..)| *at <= finished);
        *retired = keep;
        done
    };
    if release_done.is_empty() {
        return;
    }
    let batch_bytes = release_done
        .iter()
        .fold(0usize, |acc, (_, b, _)| acc.saturating_add(*b));
    if crate::perf_flags::opt_release_held()
        && batch_bytes <= REAPER_BYTE_BUDGET
        && let Some(tx) = reaper_tx()
    {
        let prev = REAPER_BYTES.fetch_add(batch_bytes, Ordering::Relaxed);
        if prev.saturating_add(batch_bytes) <= REAPER_BYTE_BUDGET {
            if let Err(
                std::sync::mpsc::TrySendError::Full((bytes, batch))
                | std::sync::mpsc::TrySendError::Disconnected((bytes, batch)),
            ) = tx.try_send((batch_bytes, release_done))
            {
                if bytes != 0 {
                    REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
                }
                drop(batch);
            }
            return;
        }
        REAPER_BYTES.fetch_sub(batch_bytes, Ordering::Relaxed);
    }
    drop(release_done);
}

/// Immediately offloads an already-settled release-only object to `larp-reaper`
/// when `LARP_OPT_RELEASE_HELD` is active and within budget; else drops inline.
pub(crate) fn reap_now<T: Send + 'static>(bytes: usize, object: T) {
    if crate::perf_flags::opt_release_held()
        && bytes <= REAPER_BYTE_BUDGET
        && let Some(tx) = reaper_tx()
    {
        let prev = REAPER_BYTES.fetch_add(bytes, Ordering::Relaxed);
        if prev.saturating_add(bytes) <= REAPER_BYTE_BUDGET {
            let entry: ReleaseEntry = (0, bytes, Box::new(object));
            if let Err(
                std::sync::mpsc::TrySendError::Full((b, batch))
                | std::sync::mpsc::TrySendError::Disconnected((b, batch)),
            ) = tx.try_send((bytes, vec![entry]))
            {
                if b != 0 {
                    REAPER_BYTES.fetch_sub(b, Ordering::Relaxed);
                }
                drop(batch);
            }
            return;
        }
        REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
    }
    drop(object);
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
pub(super) static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line (`crate::shadow::memory_line`): the objects that
/// wait for a submission to finish now ([`RETIRED`], [`RETIRED_RELEASE`]).
pub(crate) fn retired_waiting() -> usize {
    let retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner()).len();
    retired + RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline creations and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses, in three runs, each came within 5 ms of a
/// pipeline creation that no line of the log tied to them.
pub(super) static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
pub(super) const TRAIL_MOST: usize = 96;

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]).
pub(crate) fn trail(what: impl FnOnce() -> String) {
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
pub(super) static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub(super) fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What the submitting thread is doing now and for how long (the stall
/// observer's report, `crate::stall::say`).
pub(crate) fn submitting_now() -> String {
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions",
        1 => "preparing a submission",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote",
    };
    format!(
        "the submitting thread is {phase} (of {} lists) for {:.1} ms",
        SUBMITTING[1].load(Ordering::Relaxed),
        now_us().saturating_sub(SUBMITTING[2].load(Ordering::Relaxed)) as f64 / 1000.0
    )
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline creations running,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = SUBMITTING[0].load(Ordering::Relaxed);
    // Submissions sent ahead ([`late`]) run on the card whatever the
    // submitting thread is doing.
    let open = STARTED.load(Ordering::Relaxed).saturating_sub(FINISHED.load(Ordering::Relaxed));
    let card = match (phase, open) {
        (2, _) => String::new(),
        (_, 0) => " (nothing of ours was running on the card)".to_owned(),
        (_, n) => format!(" ({n} submissions started and not finished)"),
    };
    let phase = match phase {
        0 => "between submissions",
        1 => "preparing a submission",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote",
    };
    let mut text = format!(
        "the submitting thread was {phase}{card}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed. Then the flights still in the line, with their
/// lists' pipelines (those the relay took out of it to land are said
/// where it finds the removal, [`Host::relay_land`]); not waited for if
/// another thread holds the line.
pub(crate) fn log_removal_context() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("device removal: {}", removal_context());
    let line = match LINE.try_lock() {
        Ok(line) => line,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            tracing::error!("device removal: the line of flights sent ahead was held by another thread; its flights are not said");
            return;
        }
    };
    let flights = flights_of(&line);
    if !flights.is_empty() {
        say_flights(&flights, "in the line at the removal", 0, true);
    }
}

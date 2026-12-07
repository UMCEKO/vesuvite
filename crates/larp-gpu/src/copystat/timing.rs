#[allow(unused_imports)]
use super::*;

/// Microseconds since the first call.
pub(super) fn now_us() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// When the last frame was presented and when the last submission returned
/// ([`now_us`]), and whether a list call and a submission followed that
/// present yet.
pub(super) static PRESENTED_AT: AtomicU64 = AtomicU64::new(0);
pub(super) static SUBMITTED_AT: AtomicU64 = AtomicU64::new(0);
pub(super) static RECORDED_SINCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
pub(super) static SUBMITTED_SINCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// What a thread that submits did between its submissions and in them
/// (microseconds; list calls in nanoseconds).
#[derive(Default, Clone, Copy)]
pub(super) struct Submitter {
    pub(super) submissions: u64,
    /// From a submission's return to the next one's call: wall time, of it
    /// the thread running (user, kernel), and inside our list calls.
    pub(super) between: u64,
    pub(super) between_user: u64,
    pub(super) between_kernel: u64,
    pub(super) between_ours: u64,
    /// Waiting for the submission lock itself; from holding it to the
    /// preparing (settles for flights in the air, the sweep:
    /// these two were once one figure, "waiting for the submission lock");
    /// running inside submissions; their wall time in all.
    pub(super) lock: u64,
    pub(super) before: u64,
    pub(super) inside_user: u64,
    pub(super) inside_kernel: u64,
    pub(super) inside_wall: u64,
}

/// By thread: the submitting threads, and list-call time (nanoseconds,
/// calls) of every recording thread.
pub(super) static SUBMITTERS: Mutex<Vec<(u32, Submitter)>> = Mutex::new(Vec::new());
pub(super) static RECORDERS: Mutex<Vec<(u32, u64, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// This thread's last submission: when it returned ([`now_us`]) and the
    /// thread's processor time then (user, kernel).
    pub(super) static LEFT: std::cell::Cell<Option<(u64, u64, u64)>> = const { std::cell::Cell::new(None) };
    /// The thread's processor time when its running submission was called,
    /// and the time then ([`now_us`]).
    pub(super) static ENTERED: std::cell::Cell<(u64, u64, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
    /// List-call nanoseconds of this thread since its last submission.
    pub(super) static OURS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// List-call time not yet added to `RECORDERS` (nanoseconds, calls).
    pub(super) static UNSENT: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

#[cfg(windows)]
pub(super) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

#[cfg(target_os = "linux")]
pub(super) fn thread_id() -> u32 {
    crate::os::current_tid()
}

#[cfg(windows)]
pub(super) fn micros(t: windows_sys::Win32::Foundation::FILETIME) -> u64 {
    (u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)) / 10
}

/// This thread's processor time so far (user, kernel), in microseconds.
#[cfg(windows)]
pub(super) fn thread_times() -> (u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: our own thread and four valid out pointers.
    unsafe { GetThreadTimes(GetCurrentThread(), &mut created, &mut exited, &mut kernel, &mut user) };
    (micros(user), micros(kernel))
}

#[cfg(target_os = "linux")]
pub(super) fn thread_times() -> (u64, u64) {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut ru) };
    let us = |tv: libc::timeval| (tv.tv_sec as u64) * 1_000_000 + (tv.tv_usec as u64);
    (us(ru.ru_utime), us(ru.ru_stime))
}

/// The process's processor time so far (user, kernel), in microseconds.
#[cfg(windows)]
pub(super) fn process_times() -> (u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: our own process and four valid out pointers.
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) };
    (micros(user), micros(kernel))
}

#[cfg(target_os = "linux")]
pub(super) fn process_times() -> (u64, u64) {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let us = |tv: libc::timeval| (tv.tv_sec as u64) * 1_000_000 + (tv.tv_usec as u64);
    (us(ru.ru_utime), us(ru.ru_stime))
}

pub(super) fn submitter(all: &mut Vec<(u32, Submitter)>, id: u32) -> &mut Submitter {
    let at = match all.iter().position(|s| s.0 == id) {
        Some(at) => at,
        None => {
            all.push((id, Submitter::default()));
            all.len() - 1
        }
    };
    &mut all[at].1
}

/// A list call on this thread that began at `started` has returned.
pub(crate) fn recorded(started: std::time::Instant) {
    let ns = started.elapsed().as_nanos() as u64;
    add(C::RecordCalls, 1);
    add(C::RecordNs, ns);
    if !RECORDED_SINCE.load(Relaxed) && !RECORDED_SINCE.swap(true, Relaxed) {
        let began = now_us().saturating_sub(ns / 1000);
        add(C::UntilRecordUs, began.saturating_sub(PRESENTED_AT.load(Relaxed)));
        first_call_after_present(began);
    }
    OURS.with(|o| o.set(o.get() + ns));
    let (unsent, calls) = UNSENT.with(|u| u.get());
    let (unsent, calls) = (unsent + ns, calls + 1);
    // By thread, a couple of milliseconds at a time.
    if unsent < 2_000_000 {
        UNSENT.with(|u| u.set((unsent, calls)));
        return;
    }
    UNSENT.with(|u| u.set((0, 0)));
    let id = thread_id();
    let mut all = RECORDERS.lock().unwrap_or_else(|e| e.into_inner());
    match all.iter_mut().find(|r| r.0 == id) {
        Some(r) => (r.1, r.2) = (r.1 + unsent, r.2 + calls),
        None => all.push((id, unsent, calls)),
    }
}

/// A submission is called on this thread (before it waits for the
/// submission lock).
pub(crate) fn submission_begins() {
    let now = now_us();
    if !SUBMITTED_SINCE.load(Relaxed) && !SUBMITTED_SINCE.swap(true, Relaxed) {
        add(C::UntilSubmitUs, now.saturating_sub(PRESENTED_AT.load(Relaxed)));
    }
    let (user, kernel) = thread_times();
    ENTERED.with(|e| e.set((user, kernel, now)));
    let ours = OURS.with(|o| o.replace(0));
    if let Some((left, u, k)) = LEFT.with(|l| l.get()) {
        let mut all = SUBMITTERS.lock().unwrap_or_else(|e| e.into_inner());
        let s = submitter(&mut all, thread_id());
        s.between += now.saturating_sub(left);
        s.between_user += user.saturating_sub(u);
        s.between_kernel += kernel.saturating_sub(k);
        s.between_ours += ours;
    }
}

/// The submission returns; it waited `lock` microseconds for the
/// submission lock, and `before` from then until its preparing began.
pub(crate) fn submission_ends(lock: u64, before: u64) {
    let now = now_us();
    SUBMITTED_AT.store(now, Relaxed);
    let (user, kernel) = thread_times();
    let (u, k, called) = ENTERED.with(|e| e.get());
    LEFT.with(|l| l.set(Some((now, user, kernel))));
    OURS.with(|o| o.set(0));
    let mut all = SUBMITTERS.lock().unwrap_or_else(|e| e.into_inner());
    let s = submitter(&mut all, thread_id());
    s.submissions += 1;
    s.lock += lock;
    s.before += before;
    s.inside_user += user.saturating_sub(u);
    s.inside_kernel += kernel.saturating_sub(k);
    s.inside_wall += now.saturating_sub(called);
}

/// The title calls its present (before our own copy to the window runs).
pub(crate) fn present_begins() {
    add(C::TailUs, now_us().saturating_sub(SUBMITTED_AT.load(Relaxed)));
}

/// A frame was presented.
pub(crate) fn presented() {
    add(C::Frames, 1);
    PRESENTED_AT.store(now_us(), Relaxed);
    RECORDED_SINCE.store(false, Relaxed);
    SUBMITTED_SINCE.store(false, Relaxed);
}

#[cfg(windows)]
pub(super) fn page_faults() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    u64::from(c.PageFaultCount)
}

#[cfg(target_os = "linux")]
pub(super) fn page_faults() -> u64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    (ru.ru_minflt + ru.ru_majflt) as u64
}

thread_local! {
    /// The thread is one of ours ([`own_thread`]).
    pub(super) static OWN_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The calling thread is one of ours (the relay): fence events it sets are
/// counted as set by us, behind flights.
pub(crate) fn own_thread() {
    OWN_THREAD.with(|o| o.set(true));
}

/// The title's fence events (`crate::fence`): who asked for each that was
/// not set at once, and when ([`now_us`]).
pub(super) static FENCE_ASKS: Mutex<Vec<(usize, u64, u32)>> = Mutex::new(Vec::new());
/// Since the last report: events set that had waited, their microseconds,
/// the longest, those set by a thread of ours (behind flights); frames in
/// which an event was set between the present and the first list call,
/// the microseconds from that event to the call, those where the call was
/// on the thread that had asked for the event.
pub(super) static FENCE_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// By the thread that asked: events, microseconds until they were set.
pub(super) static FENCE_ASKERS: Mutex<Vec<(u32, u64, u64)>> = Mutex::new(Vec::new());
/// The last event set that had waited: when, and the thread that asked.
pub(super) static FENCE_LAST_SET: Mutex<(u64, u32)> = Mutex::new((0, 0));

/// The title asked for `event` at a fence value not reached yet.
pub(crate) fn fence_asked(event: usize) {
    let mut asks = FENCE_ASKS.lock().unwrap_or_else(|e| e.into_inner());
    asks.retain(|a| a.0 != event);
    asks.push((event, now_us(), thread_id()));
}

/// The fence reached the value `event` waited for: it is set now.
pub(crate) fn fence_set(event: usize) {
    let now = now_us();
    let ask = {
        let mut asks = FENCE_ASKS.lock().unwrap_or_else(|e| e.into_inner());
        asks.iter().position(|a| a.0 == event).map(|i| asks.swap_remove(i))
    };
    let Some((_, asked, asker)) = ask else {
        return;
    };
    let waited = now.saturating_sub(asked);
    FENCE_STATS[0].fetch_add(1, Relaxed);
    FENCE_STATS[1].fetch_add(waited, Relaxed);
    FENCE_STATS[2].fetch_max(waited, Relaxed);
    if OWN_THREAD.with(|o| o.get()) {
        FENCE_STATS[3].fetch_add(1, Relaxed);
    }
    {
        let mut askers = FENCE_ASKERS.lock().unwrap_or_else(|e| e.into_inner());
        match askers.iter_mut().find(|a| a.0 == asker) {
            Some(a) => (a.1, a.2) = (a.1 + 1, a.2 + waited),
            None => askers.push((asker, 1, waited)),
        }
    }
    *FENCE_LAST_SET.lock().unwrap_or_else(|e| e.into_inner()) = (now, asker);
}

/// The first list call after a present began at `began` ([`now_us`]).
pub(super) fn first_call_after_present(began: u64) {
    let (set, asker) = *FENCE_LAST_SET.lock().unwrap_or_else(|e| e.into_inner());
    if set > PRESENTED_AT.load(Relaxed) && set <= began {
        FENCE_STATS[4].fetch_add(1, Relaxed);
        FENCE_STATS[5].fetch_add(began - set, Relaxed);
        FENCE_STATS[6].fetch_add(u64::from(asker == thread_id()), Relaxed);
    }
}

/// The title's fence events, and by the thread that asked for them.
pub(super) fn log_threads(frames: f64) {
    let per = |us: u64| us as f64 / 1e3 / frames;
    let fence = FENCE_STATS.each_ref().map(|f| f.swap(0, Relaxed));
    let mut askers = std::mem::take(&mut *FENCE_ASKERS.lock().unwrap_or_else(|e| e.into_inner()));
    askers.sort_by_key(|a| std::cmp::Reverse(a.2));
    let asked: Vec<String> = askers
        .iter()
        .take(6)
        .map(|a| format!("thread {} {:.1} events {:.1} ms", a.0, a.1 as f64 / frames, per(a.2)))
        .collect();
    tracing::debug!(
        "  the title's fence events per frame: {:.1} asked for a value not reached yet, set {:.1} ms after the \
         asking on average ({:.1} ms in all, the longest since the last line {:.1} ms), {:.1} of them by a thread \
         of ours landing flights (fence signals sent ahead wait for the flights before them); by the thread that \
         asked: {}; an event was set between a present and the first list call after it in {:.0}% of frames, the \
         call {:.1} ms after it on average, on the thread that had asked for it in {:.0}% of those",
        fence[0] as f64 / frames,
        fence[1] as f64 / 1e3 / fence[0].max(1) as f64,
        per(fence[1]),
        fence[2] as f64 / 1e3,
        fence[3] as f64 / frames,
        if asked.is_empty() { "none".to_owned() } else { asked.join(", ") },
        100.0 * fence[4] as f64 / frames,
        fence[5] as f64 / 1e3 / fence[4].max(1) as f64,
        100.0 * fence[6] as f64 / fence[4].max(1) as f64,
    );
}

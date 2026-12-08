#[allow(unused_imports)]
use super::*;

/// How many workers make pipelines: three quarters of the logical
/// processors, 2 to 24. A worker is busy for the whole of a compile (the
/// driver's compiler runs on the calling thread), and the whole set is
/// made while the title stands at its menu ([`holding_input`]), where it
/// has little to do itself. On a 32-thread PC (16 cores) the
/// driver's compiles run side by side, at a cost each: the 176 compute
/// pipelines over 0.2 s that one run made one or two at a time took 344 s
/// there, 427 s with eight in flight (1.24 times as long each)
/// and 710 s with 24 (an offline warm of that time on an empty cache, our
/// translation on the same threads, 2.06 times): 8 / 1.24 = 6.5 and
/// 24 / 2.06 = 11.7 compiles' worth at once. Offline, 32 threads made the
/// 83,579 listed pipelines anew in 253 s.
///
/// Fewer on a PC with less memory ([`default_workers_for`]), and more
/// while the title is held at its menu ([`hold_workers_for`]): the second
/// count, of which those past the first leave when the hold ends.
/// `LARP_PRELOAD_THREADS` (or `LARP_PRELOAD_CPU`) sets one count for both:
/// `low`, `medium`, `high`, `max` or a number.
///
/// Where the host is split between CCDs (`crate::ccd`), the steady count is
/// of the background's processors and the hold's (and a set count's) of the
/// whole process's.
pub(super) fn worker_count() -> (usize, usize) {
    let available = std::thread::available_parallelism().map_or(4, |n| n.get());
    let (background, logical) = crate::ccd::worker_processors(available);
    let ram_gib = total_ram_gib();
    let default = default_workers_for(background, ram_gib);
    let env_val = std::env::var("LARP_PRELOAD_THREADS")
        .or_else(|_| std::env::var("LARP_PRELOAD_CPU"))
        .ok();
    let asked = match env_val.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("low") => Some((logical / 4).max(1)),
        Some("medium" | "med") => Some((logical / 2).max(2)),
        Some("high") => Some((logical * 3 / 4).clamp(2, 24)),
        Some("max" | "full") => Some(logical.clamp(2, 64)),
        Some(n) => n.parse::<usize>().ok().map(|v| v.clamp(1, 64)),
        None => None,
    };
    let (workers, while_held) = match asked {
        Some(n) => (n, n),
        #[cfg(target_os = "linux")]
        None => (default, linux_hold_workers_for(logical, ram_gib)),
        #[cfg(not(target_os = "linux"))]
        None => (default, hold_workers_for(logical, ram_gib)),
    };
    tracing::info!(workers, while_held, logical, background, ram_gib = ?ram_gib, "host pipeline workers: started");
    (workers, while_held)
}

/// Installed physical RAM in GiB (rounded down), or `None` if unavailable.
#[cfg(windows)]
pub(super) fn total_ram_gib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut mem = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..unsafe { std::mem::zeroed() }
    };
    // SAFETY: `dwLength` is initialized to the struct's exact size.
    if unsafe { GlobalMemoryStatusEx(&mut mem) } != 0 && mem.ullTotalPhys > 0 {
        Some(mem.ullTotalPhys >> 30)
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
pub(super) fn total_ram_gib() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: u64 = text
        .lines()
        .find_map(|l| l.strip_prefix("MemTotal:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some(kib >> 20)
}

/// Default pipeline compiler worker count: scaled to CPU threads AND capped by
/// physical RAM so concurrent D3D12 driver compiles (~400–600 MB working set each)
/// do not exhaust system memory or thrash the pagefile on 16–32 GiB PCs.
///
/// Measured on 12 threads with 32 GiB, the whole set made anew (83,961
/// pipelines, the driver's own cache empty): 8 workers 2,104 s and 9.9 GB
/// private at most, 9 workers 1,854 s and 9.5 GB, 12 workers 1,723 s and
/// 11.5 GB with 13 GB of the PC's memory still free.
pub(super) fn default_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    let cpu_target = (logical * 3 / 4).clamp(2, 24);
    cpu_target.min(memory_cap(ram_gib)).max(2)
}

/// The most workers a PC's memory lets compile at once.
pub(super) fn memory_cap(ram_gib: Option<u64>) -> usize {
    // (A PC sold with n GiB reports a little under it: 31 for 32.)
    match ram_gib {
        Some(gb) if gb <= 16 => 4,
        Some(gb) if gb <= 24 => 6,
        Some(gb) if gb <= 32 => 12,
        Some(gb) if gb <= 64 => 16,
        Some(_) => 24,
        None => 8,
    }
}

/// How many workers make pipelines while the title is held at its menu
/// ([`holding_input`]): one for each logical processor, up to 24 and to what
/// the memory lets ([`memory_cap`]). The title draws its menu and nothing
/// else then, and the workers stay below its threads' priority.
pub(super) fn hold_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    logical.clamp(2, 24).min(memory_cap(ram_gib)).max(default_workers_for(logical, ram_gib))
}

/// The most workers a Linux host's memory lets compile at once: about 2 GiB each after a 12 GiB reserve.
#[cfg(target_os = "linux")]
pub(super) fn linux_memory_cap(ram_gib: Option<u64>) -> usize {
    ram_gib.map_or(8, |r| (r.saturating_sub(12) / 2).clamp(2, 64) as usize)
}

/// [`hold_workers_for`] on Linux: up to 64 workers, bounded by [`linux_memory_cap`], never below the steady count.
#[cfg(target_os = "linux")]
pub(super) fn linux_hold_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    logical.clamp(2, 64).min(linux_memory_cap(ram_gib)).max(default_workers_for(logical, ram_gib))
}

/// Whether worker `index` leaves: one of those only the hold has
/// ([`hold_workers_for`]), once the hold is over.
pub(super) fn leaves(index: usize, steady: usize, holding: bool) -> bool {
    index >= steady && !holding
}

/// The pipeline workers' stack size, if not the default (2 MiB).
///
/// The host driver compiles on these threads: under Wine, vkd3d-proton's
/// DXIL to SPIR-V translation recurses deep enough to pass 2 MiB on some of
/// the title's programs (taken from the Darner fork, `0a7cc751e`).
/// `LARP_WORKER_STACK_MB=<n>` sets it (`0`: the default); unset, 64 MiB
/// under Wine, the default elsewhere. Reserved, not committed: it costs
/// address space, not memory.
pub(super) fn worker_stack() -> Option<usize> {
    let mb = std::env::var("LARP_WORKER_STACK_MB").ok().and_then(|v| v.trim().parse::<usize>().ok());
    match mb {
        Some(0) => None,
        Some(mb) => Some(mb.min(1024) << 20),
        None => crate::host::on_wine().then_some(64 << 20),
    }
}

/// Starts the workers ([`worker_count`]) on first use.
pub(super) fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let (steady, while_held) = worker_count();
        for i in 0..while_held {
            let mut builder = std::thread::Builder::new().name(format!("larp-pipelines-{i}"));
            if let Some(stack) = worker_stack() {
                builder = builder.stack_size(stack);
            }
            let spawned = builder.spawn(move || {
                    let mut raised: Option<bool> = None;
                    let mut spread: Option<bool> = None;
                    loop {
                        if leaves(i, steady, holding_input()) {
                            WORKERS.fetch_sub(1, Ordering::Relaxed);
                            return;
                        }
                        let asked = Instant::now();
                        let (p, background) = next_for_worker(steady);
                        let holding = holding_input();
                        // Off the title's CCD where the host is split
                        // (`crate::ccd`), but over all of the process's
                        // processors while the title is held at its menu.
                        if spread != Some(holding) {
                            spread = Some(holding);
                            crate::ccd::pin_worker_thread(holding);
                        }
                        // Below the title's own threads (loading, recording),
                        // but not while it is held at its menu, where it has
                        // little to do ([`raise_in_hold`]).
                        let raise = raised_now(holding, raise_in_hold());
                        if raised != Some(raise) {
                            raised = Some(raise);
                            #[cfg(windows)]
                            // SAFETY: a plain call on our own thread.
                            unsafe {
                                use windows::Win32::System::Threading::*;
                                let priority =
                                    if raise { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_BELOW_NORMAL };
                                let _ = SetThreadPriority(GetCurrentThread(), priority);
                            }
                            #[cfg(target_os = "linux")]
                            if !raise {
                                crate::os::set_below_normal_priority();
                            }
                        }
                        let began = Instant::now();
                        BUSY.fetch_add(1, Ordering::Relaxed);
                        p.make();
                        BUSY.fetch_sub(1, Ordering::Relaxed);
                        drop(background);
                        let ns = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
                        WORKER_NS[0].fetch_add(ns(began - asked), Ordering::Relaxed);
                        WORKER_NS[1].fetch_add(ns(began.elapsed()), Ordering::Relaxed);
                        finished();
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "host pipeline workers: one not started");
            } else {
                WORKERS.fetch_add(1, Ordering::Relaxed);
                running = true;
            }
        }
        running
    })
}

/// Workers making a background (unasked) pipeline now, counted under `QUEUE`.
pub(super) static BACKGROUND_BUSY: AtomicUsize = AtomicUsize::new(0);

/// A worker's claim on one background pipeline; wakes parked workers on drop.
pub(super) struct BackgroundGuard;

impl Drop for BackgroundGuard {
    fn drop(&mut self) {
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        BACKGROUND_BUSY.fetch_sub(1, Ordering::AcqRel);
        AVAILABLE.notify_all();
    }
}

/// `LARP_PREWARM_YIELD` (default on): `0`, `false`, `off` or `no` turns the pause off.
pub(super) fn parse_prewarm_yield(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
}

pub(super) fn prewarm_yield_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_prewarm_yield(std::env::var("LARP_PREWARM_YIELD").ok().as_deref()))
}

/// Whether a worker parks instead of taking a background pipeline: yield on, title not held, a foreground burst on, and busy background workers at a quarter of `steady` (at least one).
pub(super) fn should_yield_background(
    yield_enabled: bool,
    holding: bool,
    foreground: u64,
    busy: usize,
    steady: usize,
) -> bool {
    yield_enabled && !holding && foreground > 0 && busy >= (steady / 4).max(1)
}

/// The pipeline a worker makes next: one asked for always, else a background one unless the workers yield to a foreground burst ([`should_yield_background`]). The guard is held for a background pipeline.
pub(super) fn next_for_worker(steady: usize) -> (Arc<Pending>, Option<BackgroundGuard>) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(p) = queue.pop_requested() {
            return (p, None);
        }
        let yields = should_yield_background(
            prewarm_yield_enabled(),
            holding_input(),
            FOREGROUND.load(Ordering::Acquire),
            BACKGROUND_BUSY.load(Ordering::Acquire),
            steady,
        );
        if !yields && let Some(p) = queue.pop_background() {
            BACKGROUND_BUSY.fetch_add(1, Ordering::AcqRel);
            return (p, Some(BackgroundGuard));
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// Whether the workers run at normal priority while the title is held at
/// its menu ([`holding_input`]), and below normal only from then on.
/// `LARP_PIPELINE_HOLD_PRIORITY=normal|below`.
pub(super) fn raise_in_hold() -> bool {
    static RAISE: OnceLock<bool> = OnceLock::new();
    *RAISE.get_or_init(|| parse_raise_in_hold(std::env::var("LARP_PIPELINE_HOLD_PRIORITY").ok().as_deref()))
}

pub(super) fn parse_raise_in_hold(value: Option<&str>) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("normal" | "1") => true,
        Some("below" | "below_normal" | "0") => false,
        _ => RAISE_IN_HOLD_DEFAULT,
    }
}

pub(super) const RAISE_IN_HOLD_DEFAULT: bool = cfg!(target_os = "linux");

/// Whether a worker runs at normal priority for the pipeline it makes next.
pub(super) fn raised_now(holding: bool, raise_in_hold: bool) -> bool {
    holding && raise_in_hold
}

/// The workers' time since the start, in ns: waiting for a pipeline to
/// make, and making them (of which the translations' and the host's are
/// `TRANSLATION_NS` and the blobs' counts). Read by [`say_drained`].
pub(super) static WORKER_NS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The most pipelines waiting at once since the workers last ran out.
pub(super) static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: the "host pipelines: all made" line, after
/// a batch of 10 or more.
pub(super) fn say_drained() {
    use super::super::blobs::{LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        #[cfg(target_os = "linux")]
        {
            super::super::blobs::flush_now_async();
            let (evicted, remaining) = super::super::host::HostPipeline::trim_pipeline_libraries();
            if evicted > 0 {
                tracing::info!(evicted, remaining, "pipelines: trimmed unpinned GPL stage libraries");
            }
        }
        let (from_blob, compiled) = super::super::blobs::in_play_counts();
        let kept = super::super::kept();
        tracing::debug!(
            translations_kept = kept[2],
            translation_bytes = kept[3],
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed),
            created_in_play = from_blob.n + compiled.n,
            created_in_play_from_blob = from_blob.n,
            from_blob_driver_ms = format_args!("{:.1}", from_blob.total_ms),
            from_blob_longest_ms = format_args!("{:.1}", from_blob.longest_ms),
            created_in_play_compiled = compiled.n,
            compiled_driver_ms = format_args!("{:.1}", compiled.total_ms),
            compiled_longest_ms = format_args!("{:.1}", compiled.longest_ms),
            blocked_ms_total = format_args!("{:.3}", blocked_ms()),
            kept_for_draws = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
            kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
            released_unasked = RELEASED.load(Ordering::Relaxed),
            not_made_blob_on_disk = super::super::blobs::PASSED_OVER.load(Ordering::Relaxed),
            lasting_waits_kept = KEPT[0].load(Ordering::Relaxed),
            lasting_waits_lost = KEPT[1].load(Ordering::Relaxed),
            lasting_wait_ms = KEPT_MS.load(Ordering::Relaxed),
            created_graphics = CREATED[0].load(Ordering::Relaxed),
            created_compute = CREATED[1].load(Ordering::Relaxed),
            short_wait_episodes = SHORT[0].load(Ordering::Relaxed),
            short_wait_episode_ms = SHORT[1].load(Ordering::Relaxed),
            watchdog_feeds = FEEDS.load(Ordering::Relaxed),
            resident_gb = format_args!("{:.1}", crate::host::private_resident() as f64 / 1e9),
            workers_waiting_s = WORKER_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            workers_making_s = WORKER_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            translating_s = super::super::TRANSLATION_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            waiting_for_translations_s =
                super::super::TRANSLATION_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            "host pipelines: all made"
        );
    }
}

/// Breakable-glass alpha prepass pixel shader that crashes AMD's `amdxc64`
/// shader compiler on RX 9060 XT / 9070 XT (RDNA 3/4). Skipped automatically
/// on AMD GPUs unless `LARP_AMD_GLASS_PREPASS=1`.
pub(super) const AMD_GLASS_PREPASS: &str = "cad3ecfdcdcf2a7d";

/// Parses `LARP_LEAVE_OUT` hashes (with an optional `0x` prefix) and invalid entries.
pub(super) fn parse_leave_out(value: Option<&str>) -> (Vec<String>, Vec<String>) {
    let mut hashes = Vec::new();
    let mut invalid = Vec::new();
    for raw in value.unwrap_or_default().split(',') {
        let token = raw.trim();
        if token.is_empty() {
            continue;
        }
        let hash = token
            .strip_prefix("0x")
            .or_else(|| token.strip_prefix("0X"))
            .unwrap_or(token)
            .to_ascii_lowercase();
        if hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            if !hashes.contains(&hash) {
                hashes.push(hash);
            }
        } else {
            invalid.push(token.to_owned());
        }
    }
    (hashes, invalid)
}

/// Shader hashes whose pipelines are skipped via `LARP_LEAVE_OUT=<hash>[,...]`.
pub(super) fn leave_out() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let value = std::env::var("LARP_LEAVE_OUT").ok();
        let (hashes, invalid) = parse_leave_out(value.as_deref());
        if !invalid.is_empty() {
            tracing::warn!(
                invalid = ?invalid,
                valid = hashes.len(),
                "LARP_LEAVE_OUT ignored invalid shader hash entries"
            );
        }
        hashes
    })
}

pub(super) fn amd_glass_left_out(shaders: &[Arc<Shader>]) -> bool {
    static KEEP: OnceLock<bool> = OnceLock::new();
    if *KEEP.get_or_init(|| std::env::var_os("LARP_AMD_GLASS_PREPASS").is_some_and(|v| v == "1")) {
        return false;
    }
    static IS_AMD: OnceLock<bool> = OnceLock::new();
    let is_amd = *IS_AMD.get_or_init(|| crate::host::host().is_some_and(|h| h.is_amd()));
    is_amd && shaders.iter().any(|s| s.hash.eq_ignore_ascii_case(AMD_GLASS_PREPASS))
}

pub(super) fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    if !leave_out().is_empty() && shaders.iter().any(|s| leave_out().contains(&s.hash)) {
        return Some("named in LARP_LEAVE_OUT");
    }
    if amd_glass_left_out(shaders) {
        return Some("AMD amdxc64 breakable-glass prepass crash workaround (LARP_AMD_GLASS_PREPASS=1 keeps it)");
    }
    None
}

/// `LARP_PRELOAD=1` (off unless set): the run only makes the pipelines the
/// list of earlier runs names, then leaves before any input, once the
/// list and the blobs are on disk; the next start finds them all and its
/// hold at the menu is short. `LARP_PRELOAD_FLUSH_S` (default 120): how long
/// it waits at most for the blob writer before leaving.
pub(super) fn preload_done(made: u64) {
    super::super::blobs::save_created();
    // The blobs are written by their own thread: until it has none left.
    let limit = Duration::from_secs(flush_limit_s(std::env::var("LARP_PRELOAD_FLUSH_S").ok().as_deref()));
    let began = Instant::now();
    while !flushed(super::super::blobs::queued_writes(), began.elapsed(), limit) {
        std::thread::sleep(Duration::from_millis(100));
    }
    let not_written = super::super::blobs::queued_writes();
    tracing::info!(made, blobs_not_written = not_written, "pipelines: preload done, leaving");
    std::process::exit(0);
}

pub(super) const PRELOAD_FLUSH_S: u64 = 120;

/// Whether `LARP_PRELOAD`'s value asks for a preload run, which leaves
/// before any input: only `1` (or `on`, `true`, `yes`), case and
/// surrounding whitespace ignored. Anything else, empty and `0 ` (cmd
/// keeps the space in `set LARP_PRELOAD=0 && ...`) among them, is a
/// normal run.
pub(super) fn preload_asked(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// `LARP_PRELOAD_FLUSH_S`'s value in seconds, [`PRELOAD_FLUSH_S`] when unset or not a number.
pub(super) fn flush_limit_s(value: Option<&str>) -> u64 {
    value.and_then(|s| s.trim().parse().ok()).unwrap_or(PRELOAD_FLUSH_S)
}

/// Whether a preload run leaves: the blob writer has none queued (and had
/// a moment to be handed the last), or `limit` has passed. With a fixed
/// wait of 10 s a run of 12 workers left 5,722 of 74,632 blobs unwritten.
pub(super) fn flushed(queued: u64, waited: Duration, limit: Duration) -> bool {
    waited >= limit || (queued == 0 && waited >= Duration::from_secs(1).min(limit))
}

#[cfg(test)]
mod tests {
    use super::{RAISE_IN_HOLD_DEFAULT, parse_prewarm_yield, should_yield_background};
    #[cfg(target_os = "linux")]
    use super::{default_workers_for, linux_hold_workers_for};

    #[test]
    fn raise_in_hold_defaults_on_only_on_linux() {
        assert_eq!(RAISE_IN_HOLD_DEFAULT, cfg!(target_os = "linux"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_hold_workers_scale_with_memory_and_threads() {
        assert_eq!(linux_hold_workers_for(32, Some(61)), 24);
        assert_eq!(linux_hold_workers_for(32, Some(31)), 12);
        assert_eq!(linux_hold_workers_for(16, Some(61)), 16);
        assert_eq!(linux_hold_workers_for(64, Some(125)), 56);
        assert_eq!(linux_hold_workers_for(64, Some(253)), 64);
        assert_eq!(linux_hold_workers_for(12, Some(15)), 4);
        assert_eq!(linux_hold_workers_for(1, None), 2);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_hold_workers_stay_between_the_steady_count_and_the_thread_cap() {
        for logical in 1..=96usize {
            for ram in [None, Some(0), Some(8), Some(15), Some(31), Some(61), Some(125), Some(253), Some(1024)] {
                let hold = linux_hold_workers_for(logical, ram);
                assert!(hold >= default_workers_for(logical, ram), "logical {logical} ram {ram:?}");
                assert!(hold <= logical.max(2).min(64), "logical {logical} ram {ram:?}");
            }
        }
    }

    #[test]
    fn yields_only_during_a_foreground_burst_with_enough_busy_workers() {
        assert!(should_yield_background(true, false, 1, 4, 16));
        assert!(should_yield_background(true, false, 3, 9, 16));
        assert!(!should_yield_background(true, false, 0, 16, 16));
    }

    #[test]
    fn never_yields_while_the_title_is_held() {
        for steady in 1..=16 {
            assert!(!should_yield_background(true, true, 5, steady, steady));
        }
    }

    #[test]
    fn never_yields_when_disabled() {
        for steady in 1..=16 {
            assert!(!should_yield_background(false, false, 5, steady, steady));
        }
    }

    #[test]
    fn keeps_a_reserve_of_a_quarter_of_the_steady_workers_at_least_one() {
        for steady in 1..=16usize {
            let reserve = (steady / 4).max(1);
            assert!(!should_yield_background(true, false, 1, reserve - 1, steady), "steady {steady}");
            assert!(should_yield_background(true, false, 1, reserve, steady), "steady {steady}");
            assert!(should_yield_background(true, false, 1, steady, steady), "steady {steady}");
        }
        assert_eq!((1usize / 4).max(1), 1);
        assert_eq!((16usize / 4).max(1), 4);
    }

    #[test]
    fn the_first_idle_worker_may_always_start_when_nothing_is_busy() {
        for steady in 1..=16 {
            assert!(!should_yield_background(true, false, 7, 0, steady));
        }
    }

    #[test]
    fn prewarm_yield_is_on_unless_turned_off() {
        assert!(parse_prewarm_yield(None));
        assert!(parse_prewarm_yield(Some("1")));
        assert!(parse_prewarm_yield(Some("")));
        assert!(parse_prewarm_yield(Some("yes")));
        assert!(!parse_prewarm_yield(Some("0")));
        assert!(!parse_prewarm_yield(Some(" 0 ")));
        assert!(!parse_prewarm_yield(Some("False")));
        assert!(!parse_prewarm_yield(Some("OFF")));
        assert!(!parse_prewarm_yield(Some("no")));
    }
}

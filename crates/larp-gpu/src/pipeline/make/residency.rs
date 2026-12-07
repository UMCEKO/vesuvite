#[allow(unused_imports)]
use super::*;

// The resident gameplay run reached about 65 GiB of process private commit.
// Warn about comparable workloads at startup without imposing a hard limit.
pub(super) const STARTUP_COMMIT_HEADROOM_BYTES: u64 = 64 << 30;
pub(super) const LOW_COMMIT_HEADROOM_BYTES: u64 = 8 << 30;
/// Stop retaining additional previously-drawn graphics pipelines once Windows
/// commit headroom drops below 4 GiB so 16-32 GiB PCs cannot OOM.
pub(super) const DRAWN_LOW_COMMIT_HEADROOM_BYTES: u64 = 4 << 30;
pub(super) const DRAWN_COMMIT_CHECK_STRIDE: u64 = 64;
pub(super) const COMMIT_SAMPLE_INTERVAL: Duration = Duration::from_secs(30);

pub(super) static DRAWN_COMMIT_LOW: AtomicBool = AtomicBool::new(false);
pub(super) static DRAWN_COMMIT_WARNED: AtomicBool = AtomicBool::new(false);

pub(super) fn parse_keep_drawn_pipelines(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

pub(super) fn keep_drawn_pipelines_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        // The same reading as the preload run's own check (`preload_asked`),
        // so `LARP_PRELOAD=0 ` (cmd keeps the space) is a normal run here too.
        let preload = preload_asked(std::env::var("LARP_PRELOAD").ok().as_deref());
        !preload && parse_keep_drawn_pipelines(std::env::var("LARP_KEEP_DRAWN_PIPELINES").ok().as_deref())
    })
}

pub(super) fn drawn_commit_headroom_low(headroom_bytes: u64) -> bool {
    headroom_bytes < DRAWN_LOW_COMMIT_HEADROOM_BYTES
}

pub(super) fn refresh_drawn_commit_guard() {
    if DRAWN_COMMIT_LOW.load(Ordering::Relaxed) {
        return;
    }
    if let Some(commit) = SystemCommit::sample()
        && drawn_commit_headroom_low(commit.headroom())
    {
        DRAWN_COMMIT_LOW.store(true, Ordering::Relaxed);
        if !DRAWN_COMMIT_WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                used_mib = commit.used >> 20,
                limit_mib = commit.limit >> 20,
                headroom_mib = commit.headroom() >> 20,
                floor_mib = DRAWN_LOW_COMMIT_HEADROOM_BYTES >> 20,
                "pipelines: Windows commit headroom fell below 4 GiB; pausing drawn-pipeline and quad mask variant retention to avoid OOM"
            );
        }
    }
}

pub(super) fn drawn_before(key: &str) -> bool {
    static DRAWN: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    DRAWN
        .get_or_init(|| {
            refresh_drawn_commit_guard();
            let drawn = super::super::created::drawn();
            tracing::info!(
                count = drawn.len(),
                "pipelines: graphics pipelines draws asked for in earlier runs are kept resident (LARP_KEEP_DRAWN_PIPELINES=0 to disable)"
            );
            drawn
        })
        .contains(key)
}

/// Whether a quad mask variant is kept resident once made: yes, unless the
/// Windows commit headroom fell below the drawn-pipeline floor
/// ([`refresh_drawn_commit_guard`]), which pauses this retention as it does
/// the drawn pipelines'.
pub(super) fn keeps_quad_variant(is_quad_variant: bool, commit_low: bool) -> bool {
    is_quad_variant && !commit_low
}

pub(super) fn keep_drawn_pipeline(key: &str) -> bool {
    keep_drawn_pipelines_enabled() && !DRAWN_COMMIT_LOW.load(Ordering::Relaxed) && drawn_before(key)
}

/// Sets the startup policy before any host pipelines are created.
pub fn configure_graphics_pipeline_residency(keep: bool) {
    if KEEP_GRAPHICS_PIPELINES.set(keep).is_ok() {
        tracing::info!(keep_graphics_pipelines = keep, "pipelines: graphics pipeline residency");
        if keep {
            if let Some(commit) = SystemCommit::sample() {
                commit.report(STARTUP_COMMIT_HEADROOM_BYTES, "startup");
            } else {
                tracing::warn!("resident graphics pipelines: could not read Windows system commit");
            }
        }
    }
}

pub(super) fn keep_graphics_pipelines() -> bool {
    KEEP_GRAPHICS_PIPELINES.get().copied().unwrap_or(false)
}

pub(super) struct SystemCommit {
    pub(super) used: u64,
    pub(super) limit: u64,
}

impl SystemCommit {
    #[cfg(windows)]
    pub(super) fn sample() -> Option<Self> {
        use windows_sys::Win32::System::ProcessStatus::{K32GetPerformanceInfo, PERFORMANCE_INFORMATION};
        let size = size_of::<PERFORMANCE_INFORMATION>() as u32;
        let mut info = PERFORMANCE_INFORMATION {
            cb: size,
            ..Default::default()
        };
        // SAFETY: the buffer and its size describe a writable PERFORMANCE_INFORMATION.
        if unsafe { K32GetPerformanceInfo(&mut info, size) } == 0 || info.PageSize == 0 || info.CommitLimit == 0 {
            return None;
        }
        Some(Self {
            used: (info.CommitTotal as u64).saturating_mul(info.PageSize as u64),
            limit: (info.CommitLimit as u64).saturating_mul(info.PageSize as u64),
        })
    }

    #[cfg(not(windows))]
    pub(super) fn sample() -> Option<Self> {
        None
    }

    pub(super) fn headroom(&self) -> u64 {
        self.limit.saturating_sub(self.used)
    }

    pub(super) fn report(&self, threshold: u64, phase: &str) {
        let used_mib = self.used >> 20;
        let limit_mib = self.limit >> 20;
        let headroom_mib = self.headroom() >> 20;
        if self.headroom() < threshold {
            tracing::warn!(
                phase, used_mib, limit_mib, headroom_mib,
                warning_below_mib = threshold >> 20,
                "resident graphics pipelines: Windows commit headroom is low. Close other apps, check the Windows page file, or disable pipeline retention and restart."
            );
        } else {
            tracing::info!(phase, used_mib, limit_mib, headroom_mib, "resident graphics pipelines: Windows system commit");
        }
    }
}

/// Graphics pipelines kept for draws, including those retained at warmup, compute
/// pipelines (all kept), and the graphics pipelines released as soon as
/// made because nothing had asked ([`Pending::make`]).
pub(super) static KEPT_FOR_DRAWS: AtomicU64 = AtomicU64::new(0);
pub(super) static KEPT_COMPUTE: AtomicU64 = AtomicU64::new(0);
pub(super) static RELEASED: AtomicU64 = AtomicU64::new(0);

/// Signalled whenever a worker has made a pipeline.
pub(super) static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
pub(super) const WAIT_BUDGET: Duration = Duration::from_millis(500);

/// Pipelines queued and not made yet.
pub(super) static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

#[cfg(target_os = "linux")]
pub(crate) fn is_bulk_warming() -> bool {
    WAITING.load(Ordering::Relaxed) > 64
}

/// Title threads inside a foreground pipeline burst ([`ForegroundGuard`]).
pub(super) static FOREGROUND: AtomicU64 = AtomicU64::new(0);

/// Marks a title thread as inside a foreground pipeline burst; background workers yield meanwhile.
pub(super) struct ForegroundGuard;

impl ForegroundGuard {
    pub(super) fn enter() -> Self {
        FOREGROUND.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for ForegroundGuard {
    fn drop(&mut self) {
        FOREGROUND.fetch_sub(1, Ordering::AcqRel);
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        AVAILABLE.notify_all();
    }
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    let frame = crate::frame::current();
    if p.asked.load(Ordering::Relaxed) == u64::MAX
        && p.asked.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        if let Some(base) = &p.base {
            // The next start makes the variant with its pipeline ([`listed`]).
            super::super::created::note_quad(&base.key);
        }
        if !p.computes() {
            // The next start keeps it resident once made ([`drawn_before`]).
            super::super::created::note_drawn(&p.key);
        }
    }
    if p.made.get().is_none() {
        let _fg = ForegroundGuard::enter();
        start(p, REQUESTED);
        match budgeted_wait(
            p.lasting(),
            p.base.is_some(),
            p.dropped_once.load(Ordering::Relaxed),
            pipeline_wait_budget(),
            quad_variant_waits(),
        ) {
            BudgetedWait::SkipQuadVariant => {
                // `quad_mask` variant: `draw::State::quad_pipeline` seamlessly falls
                // back to the already-compiled `base` pipeline while workers compile
                // this variant in the background. Spend 0 ms of the frame's wait
                // budget so normal pipelines keep the full budget.
            }
            BudgetedWait::Wait(budget) => {
                wait_budgeted(p, frame, budget);
                if p.made.get().is_none() {
                    // This pipeline has now lost a draw to the budget once;
                    // the next ask waits in full (below), so an unknown
                    // one-time draw can only be lost once, never forever.
                    p.dropped_once.store(true, Ordering::Relaxed);
                }
            }
            BudgetedWait::DefaultPath => {
                if waits_for_all() {
                    wait_for(p, frame);
                } else {
                    wait(p, frame);
                    if p.made.get().is_none() && p.lasting() && p.asked.load(Ordering::Relaxed) == frame {
                        wait_lasting(p, frame);
                    }
                }
            }
        }
    }
    p.made.get()?.as_ref()
}

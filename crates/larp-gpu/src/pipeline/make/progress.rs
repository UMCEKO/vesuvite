#[allow(unused_imports)]
use super::*;

/// Queues every pipeline the list of earlier runs names
/// (`super::created`), on a thread of its own, and starts the progress
/// ([`progress`]). The title creates its first pipelines in its first
/// seconds, before its menu; from then the workers have the whole set, the
/// second batch included, which the title itself creates only when its
/// world loads.
///
/// Prewarm quad mask variants ([`Pending::quad_of`]) only for pipeline
/// keys a previous draw requested. Many pipelines share render targets
/// with fading draws but never use the mask. A first request for a new
/// variant is handled by [`ready`], including its usual cache lookup.
pub(super) fn listed() {
    HOLD.store(true, Ordering::Relaxed);
    let spawned = std::thread::Builder::new().name("larp-pipelines-listed".into()).spawn(|| {
        let began = Instant::now();
        let bytes = super::super::created::container_bytes();
        let mut stored = super::super::created::ListedShaders::new(&bytes);
        let with_variant = super::super::created::quads();
        let [mut queued, mut variants, mut without_shader] = [0u64; 3];
        #[cfg(windows)]
        {
            super::super::created::visit_list(|listed| {
                let shaders: Option<Vec<Arc<Shader>>> = listed
                    .shaders
                    .iter()
                    .map(|(stage, hash)| stored.resolve(stage, hash))
                    .collect();
                let Some(shaders) = shaders else {
                    without_shader += 1;
                    return;
                };
                let p = shared(Pending::new(shaders, listed.graphics()));
                queue(&p);
                queued += 1;
                if p.graphics.is_some() && with_variant.contains(p.key()) {
                    queue(&shared(Pending::quad_of(&p)));
                    variants += 1;
                }
            });
            tracing::info!(
                listed = queued + without_shader,
                queued,
                quad_mask_variants = variants,
                without_a_stored_shader = without_shader,
                ms = began.elapsed().as_millis() as u64,
                "pipelines: those of the title's creations in earlier runs are queued"
            );
        }
        #[cfg(target_os = "linux")]
        {
            let mut jobs: Vec<Arc<Pending>> = Vec::new();
            super::super::created::visit_list(|listed| {
                let shaders: Option<Vec<Arc<Shader>>> = listed
                    .shaders
                    .iter()
                    .map(|(stage, hash)| stored.resolve(stage, hash))
                    .collect();
                let Some(shaders) = shaders else {
                    without_shader += 1;
                    return;
                };
                let p = shared(Pending::new(shaders, listed.graphics()));
                queued += 1;
                if p.graphics.is_some() && with_variant.contains(p.key()) {
                    let q = shared(Pending::quad_of(&p));
                    jobs.push(p);
                    jobs.push(q);
                    variants += 1;
                } else {
                    jobs.push(p);
                }
            });
            let (ordered, unique_stage_jobs) = order_listed_for_warm(jobs);
            queue_batch(&ordered);
            tracing::info!(
                listed = queued + without_shader,
                queued,
                unique_stage_jobs,
                quad_mask_variants = variants,
                without_a_stored_shader = without_shader,
                ms = began.elapsed().as_millis() as u64,
                "pipelines: those of the title's creations in earlier runs are queued"
            );
        }
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread to queue the listed ones");
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    }
    progress();
}

/// Whether [`listed`] has queued all it had.
pub(super) static LISTED_QUEUED: AtomicBool = AtomicBool::new(false);

/// Whether the title is kept at its menu ([`holding_input`]).
pub(super) static HOLD: AtomicBool = AtomicBool::new(false);

/// Whether the title gets no input yet: from its first creation of a
/// pipeline until the workers' queue has been empty for [`HOLD_EMPTY`]
/// with the listed pipelines queued. The title's menu shows and its world
/// does not start; the menu's own first batch is created within 4 s of
/// the first creation (58,003 graphics pipelines), far
/// faster than the workers make it, so a queue that long empty has no
/// more coming before a button is pressed. Held once: the pipelines the title creates
/// later (the second batch of a first run, with no list; tens in play)
/// are made beside the title.
pub(super) fn no_hold() -> bool {
    static NO_HOLD: OnceLock<bool> = OnceLock::new();
    *NO_HOLD.get_or_init(|| std::env::var("LARP_NO_HOLD").as_deref() == Ok("1"))
}

pub fn holding_input() -> bool {
    if no_hold() {
        return false;
    }
    HOLD.load(Ordering::Relaxed)
}

pub(super) const HOLD_EMPTY: Duration = Duration::from_secs(3);

/// Whether the title stands in [`wait_until_all_made`] (its watchdog is
/// fed meanwhile, [`feeder`]).
pub(super) static AT_PHASES: AtomicBool = AtomicBool::new(false);

/// Returns when no pipeline is queued or being made: called on the
/// title's thread where the title itself waits for all its pipeline jobs,
/// at the end of the routine that builds its render phases
/// (`frame_render_phases_create`).
/// That routine's constructors create the
/// title's second batch, some 23,500 pipelines, after the start is
/// pressed, and then wait with no limit for the console's compiles; here
/// a creation returns at once, so that wait is over at once and the world
/// started 23 s later with the batch still being made. In a run whose
/// list named the batch ([`listed`]) the queue is empty by then, and this
/// returns at once; in a first run the title stands on its loading screen
/// until the batch is made, the count at the top ([`progress`]).
pub fn wait_until_all_made() {
    if no_hold() {
        return;
    }
    let began = Instant::now();
    let waiting = WAITING.load(Ordering::Relaxed);
    feeder();
    AT_PHASES.store(true, Ordering::Relaxed);
    while WAITING.load(Ordering::Relaxed) > 0 {
        std::thread::sleep(Duration::from_millis(50));
    }
    AT_PHASES.store(false, Ordering::Relaxed);
    tracing::info!(
        queued_at_its_start = waiting,
        ms = began.elapsed().as_millis() as u64,
        "pipelines: the title's render phases are built, it was held until every queued pipeline was made"
    );
}

/// Pipelines made of those ever queued (by workers and by title threads).
pub(super) static FINISHED: AtomicU64 = AtomicU64::new(0);

/// One left the queue made.
pub(super) fn finished() {
    FINISHED.fetch_add(1, Ordering::Relaxed);
    if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
        #[cfg(target_os = "linux")]
        super::release_prewarm_code();
        say_drained();
    }
}

/// Starts the thread that shows the queue's progress across the top of
/// the picture while pipelines are being made, a bar and "made / of" for
/// the batch since the queue was last empty (while the title is held, and
/// later for a batch of [`SHOWN_FROM`] or more), and that ends the hold.
pub(super) fn progress() {
    /// A batch smaller than this after the hold is not shown: a handful
    /// made in play would flash the bar.
    const SHOWN_FROM: u64 = 10;
    let spawned = std::thread::Builder::new().name("larp-pipelines-progress".into()).spawn(|| {
        // What was finished when the batch began, and since when the queue is empty.
        let mut batch_from = FINISHED.load(Ordering::Relaxed);
        let mut batch_made_from = super::super::blobs::MADE.load(Ordering::Relaxed);
        let mut batch_loaded_from = super::super::blobs::LOADED.load(Ordering::Relaxed);
        let mut empty_since: Option<Instant> = None;
        let mut shown: Option<(u64, u64, bool)> = None;
        let mut last_log = Instant::now();
        let mut last_commit_sample = Instant::now();
        let mut commit_warning_active = false;
        loop {
            std::thread::sleep(Duration::from_millis(250));
            if (keep_graphics_pipelines() || keep_drawn_pipelines_enabled())
                && last_commit_sample.elapsed() >= COMMIT_SAMPLE_INTERVAL
            {
                last_commit_sample = Instant::now();
                if let Some(commit) = SystemCommit::sample() {
                    if keep_graphics_pipelines() {
                        let low = commit.headroom() < LOW_COMMIT_HEADROOM_BYTES;
                        if low && !commit_warning_active {
                            commit.report(LOW_COMMIT_HEADROOM_BYTES, "running");
                        }
                        commit_warning_active = low;
                    }
                    if keep_drawn_pipelines_enabled() && drawn_commit_headroom_low(commit.headroom()) {
                        refresh_drawn_commit_guard();
                    }
                }
            }
            let waiting = WAITING.load(Ordering::Relaxed);
            let made = FINISHED.load(Ordering::Relaxed).saturating_sub(batch_from);
            let of = made + waiting;
            let compiled = super::super::blobs::MADE.load(Ordering::Relaxed).saturating_sub(batch_made_from);
            let loaded = super::super::blobs::LOADED.load(Ordering::Relaxed).saturating_sub(batch_loaded_from);
            let loading_cache = loaded > 0 && loaded >= compiled;
            let hold = HOLD.load(Ordering::Relaxed);
            if waiting > 0 && last_log.elapsed() >= Duration::from_secs(3) {
                last_log = Instant::now();
                let busy = BUSY.load(Ordering::Relaxed);
                let note = super::super::blobs::removal_note();
                tracing::debug!(made, of, waiting, busy, hold, in_flight = %note, "pipelines: progress");
            }
            if waiting == 0 {
                let since = *empty_since.get_or_insert_with(Instant::now);
                if hold && LISTED_QUEUED.load(Ordering::Relaxed) && since.elapsed() >= HOLD_EMPTY {
                    HOLD.store(false, Ordering::Relaxed);
                    tracing::info!(
                        made,
                        resident_graphics = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
                        loaded_with_blob = super::super::blobs::LOADED.load(Ordering::Relaxed),
                        skipped_with_blob = super::super::blobs::PASSED_OVER.load(Ordering::Relaxed),
                        created_without_blob = super::super::blobs::MADE.load(Ordering::Relaxed),
                        "pipelines: every queued one is made, the title gets its input"
                    );
                    crate::shader_cache::mark_generation_complete();
                    #[cfg(target_os = "linux")]
                    {
                        let (probe_hits, probe_misses) = super::super::blobs::linux_probe_counts();
                        let (peak_bytes, prewarm_spirv_refused) = super::prewarm_code_stats();
                        tracing::info!(
                            spirv_reloads = super::super::translate::SPIRV_RELOADS[0].load(Ordering::Relaxed),
                            spirv_reload_ms = super::super::translate::SPIRV_RELOADS[1].load(Ordering::Relaxed) / 1_000_000,
                            stage_links_linked = super::super::host::STAGE_LINKS[0].load(Ordering::Relaxed),
                            stage_links_unchanged = super::super::host::STAGE_LINKS[1].load(Ordering::Relaxed),
                            stage_links_failed = super::super::host::STAGE_LINKS[2].load(Ordering::Relaxed),
                            stage_jobs_fast = super::LIB_FAST.load(Ordering::Relaxed),
                            stage_libs_warmed = super::super::host::WARM_LIBS[0].load(Ordering::Relaxed),
                            stage_libs_failed = super::super::host::WARM_LIBS[1].load(Ordering::Relaxed),
                            probe_hits,
                            probe_misses,
                            translation_ms = super::super::translate::TRANSLATION_NS[0].load(Ordering::Relaxed) / 1_000_000,
                            translation_wait_ms = super::super::translate::TRANSLATION_NS[1].load(Ordering::Relaxed) / 1_000_000,
                            driver_warm_ms = super::super::host::WARM_DRIVER_NS.load(Ordering::Relaxed) / 1_000_000,
                            driver_compile_ms = super::super::blobs::LINUX_DRIVER_NS.load(Ordering::Relaxed) / 1_000_000,
                            prewarm_spirv_peak_mb = peak_bytes / (1024 * 1024),
                            prewarm_spirv_refused,
                            "pipelines: prewarm summary"
                        );
                    }
                    if preload_asked(std::env::var("LARP_PRELOAD").ok().as_deref()) {
                        preload_done(made);
                    }
                }
                if !HOLD.load(Ordering::Relaxed) {
                    batch_from = FINISHED.load(Ordering::Relaxed);
                    batch_made_from = super::super::blobs::MADE.load(Ordering::Relaxed);
                    batch_loaded_from = super::super::blobs::LOADED.load(Ordering::Relaxed);
                    if shown.take().is_some() {
                        crate::overlay::hide_top();
                    }
                    continue;
                }
            } else {
                empty_since = None;
            }
            if (hold || of >= SHOWN_FROM) && shown != Some((made, of, loading_cache)) {
                shown = Some((made, of, loading_cache));
                crate::overlay::show_at_top(progress_panel(made, of, loading_cache));
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread for their progress, the title is not held at its menu");
        HOLD.store(false, Ordering::Relaxed);
    }
}

/// The progress panel: the count, and a bar under it, the panel widened
/// for a title longer than the English one ([`crate::overlay::Panel::fit`]).
pub(super) fn progress_panel(made: u64, of: u64, loading_cache: bool) -> crate::overlay::Panel {
    use crate::overlay::{Band, Panel, Row, Span, Tone};
    const COLUMNS: u16 = 40;
    let key = if loading_cache { "overlay.loading_pipelines" } else { "overlay.compiling_pipelines" };
    let title = larp_core::i18n::text(key);
    let count = format!("{made} / {of}");
    let count_w = larp_core::i18n::display_width(&count) as u16;
    let filled = if of == 0 { u16::MAX } else { (made * u64::from(u16::MAX) / of) as u16 };
    Panel {
        columns: COLUMNS,
        rows: vec![
            Row {
                band: Band::Plain,
                spans: vec![
                    Span { column: 0, text: title.into(), tone: Tone::Text },
                    Span { column: COLUMNS.saturating_sub(count_w), text: count, tone: Tone::Value },
                ],
            },
            Row { band: Band::Meter { parts: vec![(filled, [120, 170, 255])], mark: None, thick: 4 }, spans: Vec::new() },
        ],
    }
    .fit(COLUMNS)
}

/// Title pipelines created (with shaders): graphics and mesh, compute.
pub(super) static CREATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

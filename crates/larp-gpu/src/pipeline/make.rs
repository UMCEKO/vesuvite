//! Host pipelines are made by workers, from the start on: every pipeline
//! the list of an earlier run names ([`listed`], `super::created`) and
//! every one the title creates is queued at once, and the title is kept at
//! its menu until the queue is empty ([`holding_input`]), with the count
//! across the top of the picture ([`progress`]). Translating a shader and
//! the host driver's compile take from milliseconds to seconds each, and
//! the title draws with any of its 84,000 pipelines with no word before:
//! made at the first draw, each held the title's thread for its making
//! (one run: 1,050 first uses in 19 minutes of driving, 809 made by
//! title threads).
//!
//! A draw or dispatch whose pipeline is still not made (a first run has no
//! list, and the title creates its second batch 23 s before its world)
//! asks for it ahead of the queue and waits ([`ready`]).
//!
//! By default, a graphics pipeline made before any draw asked for it is released as
//! soon as it is made ([`Pending::make`]): what its making leaves is its
//! cached blob on disk (`super::blobs`), compiled if the host had none or
//! refused the one it had, and the first draw with it makes it again from
//! that blob, in milliseconds, on the thread that asks ([`claim`]). Kept
//! alive, each of the 95,000 held its own cache of the driver's code and
//! its SPIR-V in the host's memory for the whole run (11.7 GB resident in
//! one run, the size of the blobs on disk), for the few thousand a
//! session draws with. Set `keep_graphics_pipelines = on` or
//! `LARP_KEEP_GRAPHICS_PIPELINES=1` to retain those pipelines through first use.
//!
//! A compute pipeline is kept from its making on, as the title holds its
//! own: it creates each of its few thousand before its world. They are the
//! slowest to make again from a blob, a thread that dispatches with one not
//! made makes it itself, and a dispatch dropped meanwhile loses what later
//! passes and frames read ([`Pending::lasting`]).

use std::collections::{HashMap, VecDeque};
#[cfg(target_os = "linux")]
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state).
    key: String,
    /// The frame a draw or dispatch first asked for it in ([`first_ask`]).
    asked: AtomicU64,
    /// It was made with nothing asking for it and released
    /// ([`Pending::make`]): the title's creation of it queues it no more
    /// ([`queue`]), the first draw or dispatch with it does.
    warmed: AtomicBool,
    /// Draws and dispatches dropped while it was being made: how many, the
    /// first and the last frame ([`note_dropped`]).
    #[cfg(feature = "diagnostics")]
    dropped: Mutex<Option<(u64, u64, u64)>>,
    /// A budgeted wait already dropped a draw or dispatch with this
    /// pipeline: never budget-drop it again (`ready` waits in full), so a
    /// one-time draw unknown to [`Pending::lasting`] can only be lost once
    /// per pipeline, not forever (#335).
    dropped_once: AtomicBool,
    /// The quad mask variant of this one's pipeline ([`Pending::quad_of`]),
    /// made with its graphics state.
    base: Option<Arc<Pending>>,
    /// A unique graphics prewarm job ([`order_listed_with_hot`]), whose shaders' code is pinned once queued.
    #[cfg(target_os = "linux")]
    stage_job: AtomicBool,
    /// Its shaders hold a reference in [`PREWARM_CODE`], given back once by [`CodeRefs`].
    #[cfg(target_os = "linux")]
    code_refs: AtomicBool,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let key = key_of(shaders.iter().map(|s| (s.stage, s.hash.as_str())), graphics.as_deref());
        Pending {
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            made: OnceLock::new(),
            key,
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_once: AtomicBool::new(false),
            base: None,
            #[cfg(target_os = "linux")]
            stage_job: AtomicBool::new(false),
            #[cfg(target_os = "linux")]
            code_refs: AtomicBool::new(false),
        }
    }

    /// What the quad mask variant of `base`'s host pipeline is made from
    /// (`super::quad_pipeline`): the same shaders and graphics state, and a key
    /// of its own.
    pub(crate) fn quad_of(base: &Arc<Pending>) -> Pending {
        Pending {
            shaders: base.shaders.clone(),
            graphics: None,
            queue_state: AtomicU8::new(NOT_QUEUED),
            made: OnceLock::new(),
            key: quad_key(&base.key),
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_once: AtomicBool::new(false),
            base: Some(base.clone()),
            #[cfg(target_os = "linux")]
            stage_job: AtomicBool::new(false),
            #[cfg(target_os = "linux")]
            code_refs: AtomicBool::new(false),
        }
    }

    /// What identifies it across runs ([`key_of`]).
    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    /// Makes the host pipeline, and keeps it if it is a compute pipeline,
    /// if a draw has asked for it or if it cannot be made (which is kept
    /// as the answer); a graphics pipeline nothing has asked for is
    /// released, its blob on disk, and stands as not queued again. That
    /// choice is made under the queue's lock, where a first ask queues it
    /// ([`start`]): an ask before the choice is seen by it, and one after
    /// finds the pipeline not queued.
    fn make(&self) {
        #[cfg(target_os = "linux")]
        let _code = CodeHold::begin();
        #[cfg(target_os = "linux")]
        let _refs = CodeRefs(self);
        if self.made.get().is_some() {
            return;
        }
        if let Some(why) = left_out(&self.shaders) {
            tracing::info!(pipeline = %self.key, reason = why, "pipeline: left out");
            let _ = self.made.set(None);
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
            return;
        }
        let host = || match &self.base {
            None => HostPipeline::new(&self.shaders, self.graphics.as_deref(), false),
            Some(base) => {
                let made = HostPipeline::new(&self.shaders, base.graphics.as_deref(), true);
                if let Some(p) = &made {
                    tracing::debug!(shaders = ?self.shaders, pixel_stage_added = p.quad_stage, "quad mask variant: made");
                    #[cfg(feature = "diagnostics")]
                    crate::draw::quad_variant_made(p.quad_stage);
                }
                made
            }
        };
        // A graphics pipeline nothing has asked for is made only for its
        // blob (released below), so not at all when its blob is there
        // already (`super::blobs::unless_on_disk`): at a start after the
        // first, the listed ones were all read and created from their blobs
        // and released again, 102,687 in 43 to 47 s of the menu's hold
        // (two runs: 17 GB of blobs read). A draw asking for it
        // since makes it now; one asking later finds it released.
        // In resident mode an existing blob must still become a live D3D12
        // object during warmup, including for a quad-mask variant. Graphics
        // pipelines that draws asked for in earlier runs (`drawn-pipelines.txt`)
        // are also kept resident unless opted out or Windows commit headroom is low.
        let compute = self.computes();
        let keep_drawn = !compute && keep_drawn_pipeline(&self.key);
        // A quad mask variant is kept once made, under the same commit
        // guard as the drawn ones: the runs list a few hundred
        // (`super::created::note_quad`) and make them while the title is
        // held; released there, each was made again at its first draw, and
        // drawn whole with its base pipeline until then ([`ready`]), which
        // shows (dithered clouds flickering).
        let keep_quad = !compute && keeps_quad_variant(self.base.is_some(), DRAWN_COMMIT_LOW.load(Ordering::Relaxed));
        let keep_resident = compute || keep_quad || keep_graphics_pipelines() || keep_drawn;
        #[cfg(target_os = "linux")]
        let mut prewarm_compute = false;
        #[cfg(target_os = "linux")]
        let mut compute_fp = None;
        #[cfg(target_os = "linux")]
        let mut probed: Option<HostPipeline> = None;
        #[cfg(target_os = "linux")]
        if self.asked.load(Ordering::Relaxed) == u64::MAX {
            use super::blobs::{CompileScopeGuard, Probe, WarmCheck};
            use super::host::WarmOutcome;
            use larp_gpu_abi::pipeline::CompileScope;
            if compute {
                let verdict = super::blobs::linux_warm_check(&self.key, || {
                    compute_fp = HostPipeline::warm_fingerprint(&self.shaders, None, false);
                    compute_fp
                });
                match verdict {
                    WarmCheck::Trusted | WarmCheck::Verified => {
                        let outcome = {
                            let _scope = CompileScopeGuard::new(CompileScope::Prewarm);
                            super::blobs::linux_probe(&host)
                        };
                        match outcome {
                            Probe::Hit(p) => probed = Some(p),
                            Probe::Miss => {
                                super::blobs::linux_invalidate_warmed(&self.key);
                                prewarm_compute = true;
                            }
                            Probe::Unsupported => {
                                super::blobs::linux_count_passed_over();
                                if self.release_if_unasked(false) {
                                    let (lock, done) = &DONE;
                                    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
                                    done.notify_all();
                                    return;
                                }
                            }
                        }
                    }
                    WarmCheck::Compile => prewarm_compute = true,
                }
            } else if !keep_quad {
                let graphics = match &self.base {
                    None => self.graphics.as_deref(),
                    Some(base) => base.graphics.as_deref(),
                };
                let quad = self.base.is_some();
                let keys = graphics.and_then(|g| super::host::warm_stage_keys(&self.shaders, g, quad));
                let resident = keys.as_ref().is_some_and(|(pre, frag)| super::host::stages_already_warmed(pre, frag));
                let mut fp = None;
                let verdict = if resident {
                    None
                } else {
                    Some(super::blobs::linux_warm_check(&self.key, || {
                        fp = HostPipeline::warm_fingerprint(&self.shaders, graphics, quad);
                        fp
                    }))
                };
                let pin_libs = keep_drawn || keep_quad;
                let compile = || match HostPipeline::warm_graphics_pinned(&self.shaders, graphics, quad, pin_libs) {
                    WarmOutcome::Warmed(wfp) => {
                        super::blobs::linux_count_warm_compiled();
                        let fp = wfp.or(fp).or_else(|| HostPipeline::warm_fingerprint(&self.shaders, graphics, quad));
                        super::blobs::linux_note_key_warmed_fp(&self.key, fp);
                    }
                    WarmOutcome::Resident => {
                        let rfp = keys.as_ref().and_then(|(p, f)| HostPipeline::resident_fingerprint(p, f)).or(fp);
                        super::blobs::linux_note_key_warmed_fp(&self.key, rfp);
                    }
                    WarmOutcome::Failed => {}
                };
                match graphics_prewarm_step(resident, verdict) {
                    GraphicsPrewarmStep::FastPath => {
                        LIB_FAST.fetch_add(1, Ordering::Relaxed);
                        super::blobs::linux_count_passed_over();
                        let rfp = keys.as_ref().and_then(|(p, f)| HostPipeline::resident_fingerprint(p, f));
                        super::blobs::linux_note_key_warmed_fp(&self.key, rfp);
                    }
                    GraphicsPrewarmStep::Probe => {
                        let _scope = CompileScopeGuard::new(CompileScope::Prewarm);
                        match super::blobs::linux_probe(|| HostPipeline::warm_graphics_pinned(&self.shaders, graphics, quad, pin_libs).ok().then_some(())) {
                            Probe::Hit(()) | Probe::Unsupported => super::blobs::linux_count_passed_over(),
                            Probe::Miss => {
                                super::blobs::linux_invalidate_warmed(&self.key);
                                compile();
                            }
                        }
                    }
                    GraphicsPrewarmStep::Compile => {
                        let _scope = CompileScopeGuard::new(CompileScope::Prewarm);
                        compile();
                    }
                }
                if self.release_if_unasked(false) {
                    let (lock, done) = &DONE;
                    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
                    done.notify_all();
                    return;
                }
            }
        }
        let warming = cfg!(windows) && self.needs_blob_only(keep_resident);
        #[cfg(target_os = "linux")]
        let scope = prewarm_compute.then(|| {
            super::blobs::CompileScopeGuard::new(larp_gpu_abi::pipeline::CompileScope::Prewarm)
        });
        #[cfg(target_os = "linux")]
        let (mut made, passed) = match probed.take() {
            Some(p) => (Some(p), false),
            None => super::blobs::unless_on_disk(warming, host),
        };
        #[cfg(not(target_os = "linux"))]
        let (mut made, passed) = super::blobs::unless_on_disk(warming, host);
        if passed {
            #[cfg(target_os = "linux")]
            super::blobs::linux_note_warmed(&self.key);
            let keep_on_pass = cfg!(windows) && keep_resident;
            if self.release_if_unasked(keep_on_pass) {
                let (lock, done) = &DONE;
                let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
                done.notify_all();
                return;
            }
            made = host();
        }
        #[cfg(target_os = "linux")]
        {
            drop(scope);
            if made.is_some() && compute {
                if prewarm_compute {
                    let fp = compute_fp.or_else(|| HostPipeline::warm_fingerprint(&self.shaders, None, false));
                    super::blobs::linux_note_key_warmed_fp(&self.key, fp);
                } else {
                    super::blobs::linux_note_warmed(&self.key);
                }
            }
        }
        if made.is_none() || !self.release_if_unasked(keep_resident) {
            let kept = if compute { &KEPT_COMPUTE } else { &KEPT_FOR_DRAWS };
            let prev = kept.fetch_add(u64::from(made.is_some()), Ordering::Relaxed);
            if (keep_drawn || keep_quad) && made.is_some() && (prev + 1).is_multiple_of(DRAWN_COMMIT_CHECK_STRIDE) {
                refresh_drawn_commit_guard();
            }
            let _ = self.made.set(made);
        } else {
            RELEASED.fetch_add(1, Ordering::Relaxed);
            drop(made);
        }
        {
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
        }
        #[cfg(feature = "diagnostics")]
        if let Some((count, first, last)) = self.dropped.lock().unwrap_or_else(|e| e.into_inner()).take() {
            tracing::debug!(
                count,
                first,
                last,
                shaders = %self.named(),
                "pipeline: made after draws or dispatches with it were dropped while it was being made"
            );
        }
    }

    /// Leaves a disk-warmed pipeline available to be queued by its first
    /// draw. An ask racing the warmup observes this change under QUEUE.
    pub(super) fn release_if_unasked(&self, keep_resident: bool) -> bool {
        if keep_resident {
            return false;
        }
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if self.asked.load(Ordering::Relaxed) != u64::MAX {
            return false;
        }
        self.warmed.store(true, Ordering::Relaxed);
        self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        true
    }

    pub(super) fn needs_blob_only(&self, keep_resident: bool) -> bool {
        !keep_resident && self.asked.load(Ordering::Relaxed) == u64::MAX
    }

    /// Whether it is a compute pipeline.
    fn computes(&self) -> bool {
        matches!(self.shaders.as_slice(), [only] if only.stage == "compute")
    }

    /// Whether what a draw or dispatch with it would have written can be
    /// lost for good when it is dropped ([`wait_lasting`]): a dispatch's
    /// results are read by later passes and frames, and the title's
    /// decoration bake draws its characters' skin once, while it loads.
    fn lasting(&self) -> bool {
        self.computes()
            || self.shaders.iter().any(|s| crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str()))
    }

    /// Its shaders with the title's names for them, from their containers
    /// (diagnostics).
    #[cfg(feature = "diagnostics")]
    fn named(&self) -> String {
        let named: Vec<String> = self
            .shaders
            .iter()
            .map(|s| format!("{} {} {}", s.stage, s.hash, entry_name(&s.container).unwrap_or("?")))
            .collect();
        named.join(", ")
    }
}

#[cfg(target_os = "linux")]
thread_local! {
    static HELD_CODE: std::cell::RefCell<Option<Vec<Arc<[u8]>>>> = const { std::cell::RefCell::new(None) };
}

/// The SPIR-V a [`Pending::make`] on this thread reads, held strongly until its pipeline is made.
#[cfg(target_os = "linux")]
pub(super) struct CodeHold(Option<Vec<Arc<[u8]>>>);

#[cfg(target_os = "linux")]
impl CodeHold {
    pub(super) fn begin() -> CodeHold {
        CodeHold(HELD_CODE.replace(Some(Vec::new())))
    }
}

#[cfg(target_os = "linux")]
impl Drop for CodeHold {
    fn drop(&mut self) {
        HELD_CODE.set(self.0.take());
    }
}

/// Shaders of queued unique graphics prewarm jobs, by address: how many such jobs are left, and the shader.
#[cfg(target_os = "linux")]
#[derive(Default)]
struct PrewarmCode {
    refs: HashMap<usize, (u32, Arc<Shader>)>,
    /// The most code bytes the shader table kept while a pinned shader was read.
    peak: u64,
    /// Reads of a pinned shader's code refused for the budget ([`prewarm_code_budget`]).
    refused: u64,
}

#[cfg(target_os = "linux")]
impl PrewarmCode {
    fn add_refs(&mut self, shaders: &[Arc<Shader>]) {
        for s in shaders {
            self.refs.entry(Arc::as_ptr(s) as usize).or_insert_with(|| (0, Arc::clone(s))).0 += 1;
        }
    }

    /// Gives back one reference of each of `shaders`; those left with none are returned, to be let go unlocked.
    fn dec_refs(&mut self, shaders: &[Arc<Shader>]) -> Vec<Arc<Shader>> {
        let mut gone = Vec::new();
        for s in shaders {
            let ptr = Arc::as_ptr(s) as usize;
            if let Some(entry) = self.refs.get_mut(&ptr) {
                entry.0 -= 1;
                if entry.0 == 0
                    && let Some((_, s)) = self.refs.remove(&ptr)
                {
                    gone.push(s);
                }
            }
        }
        gone
    }

    fn keeps(&mut self, ptr: usize, kept_bytes: u64, budget_bytes: u64) -> bool {
        if !self.refs.get(&ptr).is_some_and(|(n, _)| *n > 0) {
            return false;
        }
        self.peak = self.peak.max(kept_bytes);
        if kept_bytes < budget_bytes {
            return true;
        }
        self.refused += 1;
        false
    }

    fn take_all(&mut self) -> Vec<Arc<Shader>> {
        self.refs.drain().map(|(_, (_, s))| s).collect()
    }
}

/// Never held while calling `Shader::let_go_code` or reading a shader's code.
#[cfg(target_os = "linux")]
static PREWARM_CODE: Mutex<Option<PrewarmCode>> = Mutex::new(None);

#[cfg(target_os = "linux")]
const PREWARM_CODE_BUDGET_DEFAULT_MB: u64 = 1024;

/// The most SPIR-V bytes `LARP_PREWARM_SPIRV_MB` lets the shader table keep for prewarm jobs; 0 pins none.
#[cfg(target_os = "linux")]
fn prewarm_code_budget() -> u64 {
    static BUDGET: OnceLock<u64> = OnceLock::new();
    *BUDGET.get_or_init(|| parse_prewarm_code_budget(std::env::var("LARP_PREWARM_SPIRV_MB").ok().as_deref()))
}

#[cfg(target_os = "linux")]
fn parse_prewarm_code_budget(value: Option<&str>) -> u64 {
    let mb = value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(PREWARM_CODE_BUDGET_DEFAULT_MB);
    mb.min(1 << 20) << 20
}

#[cfg(target_os = "linux")]
fn with_prewarm_code<R>(f: impl FnOnce(&mut PrewarmCode) -> R) -> R {
    f(PREWARM_CODE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(PrewarmCode::default))
}

/// Gives back a made job's references to its shaders' code, once whatever ends its making.
#[cfg(target_os = "linux")]
struct CodeRefs<'a>(&'a Pending);

#[cfg(target_os = "linux")]
impl Drop for CodeRefs<'_> {
    fn drop(&mut self) {
        if self.0.code_refs.swap(false, Ordering::AcqRel) {
            let gone = with_prewarm_code(|c| c.dec_refs(&self.0.shaders));
            for s in gone {
                s.let_go_code();
            }
        }
    }
}

/// Whether `shader`'s code is kept for a queued prewarm job's making, within [`prewarm_code_budget`].
#[cfg(target_os = "linux")]
#[allow(dead_code)]
pub(super) fn prewarm_keeps(shader: &Shader) -> bool {
    let budget = prewarm_code_budget();
    if budget == 0 {
        return false;
    }
    let kept = super::kept()[3];
    with_prewarm_code(|c| c.keeps(shader as *const Shader as usize, kept, budget))
}

/// Whether a queued prewarm job still pins `shader`'s code; a membership check that touches no stats.
#[cfg(target_os = "linux")]
pub(super) fn prewarm_is_pinned(shader: &Shader) -> bool {
    if prewarm_code_budget() == 0 {
        return false;
    }
    let guard = PREWARM_CODE.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().is_some_and(|code| code.refs.contains_key(&(std::ptr::from_ref(shader) as usize)))
}

/// Lets go of all code still pinned for prewarm jobs.
#[cfg(target_os = "linux")]
#[allow(dead_code)]
pub(super) fn release_prewarm_code() {
    let all = with_prewarm_code(PrewarmCode::take_all);
    for s in all {
        s.let_go_code();
    }
}

/// The most code bytes kept while prewarm jobs pinned code, and the reads the budget refused.
#[cfg(target_os = "linux")]
#[allow(dead_code)]
pub(super) fn prewarm_code_stats() -> (u64, u64) {
    with_prewarm_code(|c| (c.peak, c.refused))
}

/// Graphics prewarm jobs whose stage libraries were all resident already.
#[cfg(target_os = "linux")]
#[allow(dead_code)]
pub(super) static LIB_FAST: AtomicU64 = AtomicU64::new(0);

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GraphicsPrewarmStep {
    /// Its stage libraries are resident: nothing to compile or probe.
    FastPath,
    /// Warmed in an earlier run: probe the driver's cache.
    Probe,
    Compile,
}

/// What an unasked graphics prewarm does, given whether its stages are resident and the warm check's verdict.
#[cfg(target_os = "linux")]
fn graphics_prewarm_step(resident: bool, verdict: Option<super::blobs::WarmCheck>) -> GraphicsPrewarmStep {
    use super::blobs::WarmCheck;
    match (resident, verdict) {
        (true, _) => GraphicsPrewarmStep::FastPath,
        (false, Some(WarmCheck::Trusted | WarmCheck::Verified)) => GraphicsPrewarmStep::Probe,
        (false, Some(WarmCheck::Compile) | None) => GraphicsPrewarmStep::Compile,
    }
}

/// Holds `bytes` until this thread's [`CodeHold`] ends; false when there is none.
#[cfg(target_os = "linux")]
pub(super) fn hold_code(bytes: &Arc<[u8]>) -> bool {
    HELD_CODE.with_borrow_mut(|held| match held {
        Some(held) => {
            if !held.iter().any(|b| Arc::ptr_eq(b, bytes)) {
                held.push(bytes.clone());
            }
            true
        }
        None => false,
    })
}

/// What identifies a title pipeline across runs: its shaders, by stage and
/// container hash, and all its graphics state holds.
pub(crate) fn key_of<'a>(shaders: impl Iterator<Item = (&'a str, &'a str)>, graphics: Option<&GraphicsState>) -> String {
    let mut key = blake3::Hasher::new();
    for (stage, hash) in shaders {
        key.update(stage.as_bytes());
        key.update(hash.as_bytes());
    }
    key.update(graphics.map(|g| g.describe()).unwrap_or_default().as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// The title's name of a shader (`PS_<name>_<hash>_Wrapped`), as its
/// container holds it (diagnostics).
#[cfg(feature = "diagnostics")]
fn entry_name(container: &[u8]) -> Option<&str> {
    const END: &[u8] = b"_Wrapped";
    let end = container.windows(END.len()).position(|w| w == END)? + END.len();
    let start = container[..end]
        .iter()
        .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
        .map_or(0, |i| i + 1);
    std::str::from_utf8(&container[start..end]).ok()
}

/// A draw or dispatch with `p` was dropped while it was being made
/// (diagnostics): its first such drop is said at once, with the shaders'
/// names; how many there were, and in which frames, when it is made. (The
/// frame lines' counts of drops by reason cover one second in five.)
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dropped(p: &Pending) {
    let frame = crate::frame::current();
    let mut dropped = p.dropped.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((count, _, last)) = dropped.as_mut() {
        *count += 1;
        *last = frame;
        return;
    }
    *dropped = Some((1, frame, frame));
    drop(dropped);
    tracing::debug!(
        frame,
        lasting = p.lasting(),
        shaders = %p.named(),
        "pipeline: a draw or dispatch dropped while it is being made (the first with this pipeline)"
    );
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

static KEEP_GRAPHICS_PIPELINES: OnceLock<bool> = OnceLock::new();

mod residency;
#[allow(unused_imports)]
pub use residency::*;

mod waits;
#[allow(unused_imports)]
pub use waits::*;

/// Waits past the frames' budgets ([`wait_lasting`]) that ended with the
/// pipeline made, and those that did not; and their milliseconds.
static KEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static KEPT_MS: AtomicU64 = AtomicU64::new(0);

/// Waits until `p` is made or `left` has passed.
fn until_made(p: &Pending, left: Duration) {
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// The key of the quad mask variant of the pipeline with `key`.
fn quad_key(key: &str) -> String {
    blake3::hash(format!("{key} quad mask").as_bytes()).to_hex()[..32].to_owned()
}

/// Title pipelines by key: the title's creation of one the list named
/// gets the one queued or made already, and so does a second creation of
/// the same.
static SHARED: Mutex<Option<HashMap<String, Arc<Pending>>>> = Mutex::new(None);

/// The one pipeline with `p`'s key.
pub(crate) fn shared(p: Pending) -> Arc<Pending> {
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    shared.get_or_insert_with(HashMap::new).entry(p.key.clone()).or_insert_with(|| Arc::new(p)).clone()
}

/// Hands `p` to the workers unless it is queued or made, or one of its
/// shaders is skipped (`LARP_SKIP_PIPELINES`).
fn queue(p: &Arc<Pending>) {
    // One made and released already has its blob: its first draw makes it.
    if p.warmed.load(Ordering::Relaxed) {
        return;
    }
    if super::skipped_shader(&p.shaders).is_none() && !p.shaders.is_empty() {
        start(p, QUEUED);
    }
}

/// At the title's creation of a pipeline: the one with its key, queued for
/// the workers. The first creation starts the listed ones ([`listed`]).
pub(crate) fn created(p: Pending) -> Arc<Pending> {
    static LISTED: std::sync::Once = std::sync::Once::new();
    LISTED.call_once(listed);
    CREATED[usize::from(p.computes())].fetch_add(1, Ordering::Relaxed);
    let p = shared(p);
    queue(&p);
    p
}

#[cfg(target_os = "linux")]
fn interleave_bucket(items: Vec<(String, String, Arc<Pending>)>) -> Vec<Arc<Pending>> {
    let mut group_idx: HashMap<String, usize> = HashMap::new();
    let mut groups: Vec<VecDeque<(String, Arc<Pending>)>> = Vec::new();
    for (primary, secondary, p) in items {
        let idx = match group_idx.get(&primary) {
            Some(&i) => i,
            None => {
                let i = groups.len();
                group_idx.insert(primary, i);
                groups.push(VecDeque::new());
                i
            }
        };
        groups[idx].push_back((secondary, p));
    }

    let mut sec_idx: HashMap<String, usize> = HashMap::new();
    let mut by_sec: Vec<VecDeque<usize>> = Vec::new();
    for (gi, group) in groups.iter().enumerate() {
        let sec = group.front().map(|(s, _)| s.as_str()).unwrap_or("");
        let si = match sec_idx.get(sec) {
            Some(&i) => i,
            None => {
                let i = by_sec.len();
                sec_idx.insert(sec.to_owned(), i);
                by_sec.push(VecDeque::new());
                i
            }
        };
        by_sec[si].push_back(gi);
    }

    let mut active_groups: Vec<usize> = Vec::with_capacity(groups.len());
    let mut sec_active: Vec<usize> = (0..by_sec.len()).collect();
    while !sec_active.is_empty() {
        let mut next_sec = Vec::with_capacity(sec_active.len());
        for si in sec_active {
            if let Some(gi) = by_sec[si].pop_front() {
                active_groups.push(gi);
                if !by_sec[si].is_empty() {
                    next_sec.push(si);
                }
            }
        }
        sec_active = next_sec;
    }

    let total: usize = groups.iter().map(VecDeque::len).sum();
    let mut out = Vec::with_capacity(total);
    while !active_groups.is_empty() {
        let mut next_groups = Vec::with_capacity(active_groups.len());
        for gi in active_groups {
            if let Some((_, p)) = groups[gi].pop_front() {
                out.push(p);
                if !groups[gi].is_empty() {
                    next_groups.push(gi);
                }
            }
        }
        active_groups = next_groups;
    }
    out
}

#[cfg(target_os = "linux")]
fn order_listed_for_warm(jobs: Vec<Arc<Pending>>) -> (Vec<Arc<Pending>>, usize) {
    order_listed_with_hot(jobs, &super::created::drawn())
}

#[cfg(target_os = "linux")]
fn order_listed_with_hot(jobs: Vec<Arc<Pending>>, hot: &HashSet<String>) -> (Vec<Arc<Pending>>, usize) {
    use super::host::{WarmFragKey, WarmPreRastKey, warm_stage_keys};
    let mut seen_cs: HashSet<String> = HashSet::new();
    let mut seen_pre_rast: HashSet<WarmPreRastKey> = HashSet::new();
    let mut seen_frag: HashSet<WarmFragKey> = HashSet::new();
    let mut unique_gfx: Vec<(String, String, Arc<Pending>)> = Vec::new();
    let mut dupes_gfx: Vec<Arc<Pending>> = Vec::new();
    let mut unique_cs: Vec<(String, String, Arc<Pending>)> = Vec::new();
    let mut dupes_cs: Vec<Arc<Pending>> = Vec::new();
    for p in jobs {
        if p.computes() {
            let cs_hash = p.shaders[0].hash.clone();
            if seen_cs.insert(cs_hash.clone()) {
                let tag = format!("cs:{cs_hash}");
                unique_cs.push((tag.clone(), tag, p));
            } else {
                dupes_cs.push(p);
            }
            continue;
        }
        let graphics = match &p.base {
            None => p.graphics.as_deref(),
            Some(base) => base.graphics.as_deref(),
        };
        let keys = graphics.and_then(|g| warm_stage_keys(&p.shaders, g, p.base.is_some()));
        if let Some((pre_key, frag_key)) = keys {
            let primary = pre_key.stage0_hash.clone();
            let secondary = frag_key.ps_hash.clone().unwrap_or_default();
            let new_pre = seen_pre_rast.insert(pre_key);
            let new_frag = seen_frag.insert(frag_key);
            if new_pre || new_frag {
                p.stage_job.store(true, Ordering::Relaxed);
                unique_gfx.push((primary, secondary, p));
            } else {
                dupes_gfx.push(p);
            }
        } else {
            dupes_gfx.push(p);
        }
    }
    let ordered_gfx = interleave_bucket(unique_gfx);
    let ordered_cs = interleave_bucket(unique_cs);
    let unique_len = ordered_gfx.len() + ordered_cs.len();
    let mut ordered = Vec::with_capacity(unique_len + dupes_gfx.len() + dupes_cs.len());
    let (hot_gfx, cold_gfx): (Vec<_>, Vec<_>) =
        ordered_gfx.into_iter().chain(dupes_gfx).partition(|p| hot.contains(p.key()));
    // Drain the hot set, then the fast graphics unique+duplicate pipelines, before long compute compiles.
    ordered.extend(hot_gfx);
    ordered.extend(cold_gfx);
    ordered.extend(ordered_cs);
    ordered.extend(dupes_cs);
    (ordered, unique_len)
}

#[cfg(target_os = "linux")]
fn queue_batch(items: &[Arc<Pending>]) {
    queue_batch_with_hot(items, &super::created::drawn());
}

#[cfg(target_os = "linux")]
fn queue_batch_with_hot(items: &[Arc<Pending>], hot: &HashSet<String>) {
    let eligible: Vec<&Arc<Pending>> = items
        .iter()
        .filter(|p| {
            !p.warmed.load(Ordering::Relaxed)
                && super::skipped_shader(&p.shaders).is_none()
                && !p.shaders.is_empty()
                && p.queue_state.load(Ordering::Relaxed) < QUEUED
        })
        .collect();
    if eligible.is_empty() {
        return;
    }
    if !workers() {
        for p in eligible {
            if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
                p.make();
            }
        }
        return;
    }
    let mut added = 0u64;
    let pin = prewarm_code_budget() > 0;
    let mut pinned: Vec<&Arc<Pending>> = Vec::new();
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    for p in eligible {
        if p.warmed.load(Ordering::Relaxed) {
            continue;
        }
        let priority = if !p.computes() && hot.contains(p.key()) { HOT } else { QUEUED };
        if let Some(new) = queue.push(p, priority)
            && new
        {
            added += 1;
            if pin && p.stage_job.load(Ordering::Relaxed) {
                pinned.push(p);
            }
        }
    }
    if !pinned.is_empty() {
        // Under the queue's lock, so no worker makes one of them before its references are counted.
        with_prewarm_code(|c| {
            for p in pinned {
                p.code_refs.store(true, Ordering::Release);
                c.add_refs(&p.shaders);
            }
        });
    }
    if added > 0 {
        let prev = WAITING.fetch_add(added, Ordering::Relaxed);
        PEAK.fetch_max(prev + added, Ordering::Relaxed);
        AVAILABLE.notify_all();
    }
}

mod progress;
#[allow(unused_imports)]
pub use progress::*;

/// Waits for `p` while frame `frame` has budget left ([`WAIT_BUDGET`]).
///
/// The frame's budget is one for all threads together: a thread that
/// waits takes what is left of it and gives back what it did not use.
/// Counted only when a wait had ended, the budget was one per thread: each
/// of the title's five recording threads began its first wait of a frame
/// with nothing counted yet and waited the whole half second, 2.5 s of
/// waiting in every frame in which pipelines were being made (several runs:
/// "2504 ms waiting for pipelines" in each such frame).
fn run_with_frame_budget(
    spent_lock: &Mutex<(u64, Duration)>,
    budget: Duration,
    frame: u64,
    f: impl FnOnce(Duration),
) {
    let left = {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        let left = budget.saturating_sub(spent.1);
        spent.1 += left;
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    f(left);
    let whole = started.elapsed();
    BLOCKED_US.fetch_add(whole.as_micros() as u64, Ordering::Relaxed);
    let waited = whole.min(left);
    {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            spent.1 = spent.1.saturating_sub(left - waited);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::PipelineWaitUs, whole.as_micros() as u64);
}

fn wait(p: &Pending, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait in the frame's budget");
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now).
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    run_with_frame_budget(&SPENT, WAIT_BUDGET, frame, |left| {
        // (A graphics pipeline takes a driver well under the budget mostly;
        // one made here can take longer, and the frame's budget is spent then.)
        if !p.computes() && claim(p) {
            make_here(p);
        } else {
            until_made(p, left);
        }
    });
}

/// Waits up to `budget` per title frame (shared across all threads) for a
/// worker to finish `p`, never calling `make_here()` on the title thread.
fn wait_budgeted(p: &Pending, frame: u64, budget: Duration) {
    let _zone = larp_tracy::zone!("pipeline: budgeted worker wait");
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    run_with_frame_budget(&SPENT, budget, frame, |left| {
        until_made(p, left);
    });
}

mod queue;
#[allow(unused_imports)]
use queue::*;

mod workers;
#[allow(unused_imports)]
pub use workers::*;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod leave_out_tests {
    use super::parse_leave_out;

    #[test]
    fn parses_prefixed_and_unprefixed_hashes_case_insensitively() {
        let (hashes, invalid) = parse_leave_out(Some(
            " 0xC10E7D95D8266D2A, 0X43FC2AF1F70920F1, c10e7d95d8266d2a, ",
        ));
        assert_eq!(hashes, [
            "c10e7d95d8266d2a",
            "43fc2af1f70920f1",
        ]);
        assert!(invalid.is_empty());
    }

    #[test]
    fn reports_non_hash_tokens_and_ignores_empty_entries() {
        let (hashes, invalid) = parse_leave_out(Some(" , all,not-a-hash,0x,1234, "));
        assert!(hashes.is_empty());
        assert_eq!(invalid, ["all", "not-a-hash", "0x", "1234"]);
        assert_eq!(parse_leave_out(None), (Vec::new(), Vec::new()));
        assert_eq!(parse_leave_out(Some(" , ")), (Vec::new(), Vec::new()));
    }
}

//! Compiled host pipelines kept on disk, one cached blob each.
//!
//! Each host pipeline's own cache, `GetCachedBlob`, is kept in a file of
//! its own, named by a hash of all that its host description holds
//! ([`name`]: kind, root signature, the translated shaders' code, which
//! changes when a translation does, and the graphics state), and handed
//! back at creation as `D3D12_CACHED_PIPELINE_STATE`. A pipeline is
//! written once, when it is made, and nothing written is written again.
//!
//! The host's pipeline library, which this replaced, is written whole at
//! every save: 5.35 GB with the pipelines of earlier translations in it,
//! over 79 s under Proton, and a run that ended before a save did lost all
//! it had compiled (two runs compiled the same 2,500 one after
//! the other).
//!
//! - An entry's name is split into its first two hex digits and the rest.
//!   Native Windows uses a directory for the adapter, driver and PIX mode,
//!   or keeps blobs in process if that identity is unavailable.
//!   Each file has a header of ours (a tag, the blob's length and a hash
//!   of it), then the host's blob. A file that is short, of another tag or
//!   whose hash does not match is counted as damaged and taken as absent.
//! - Entries are written once, by one writer thread below normal priority
//!   fed by a channel, to a temporary name and renamed when complete: a
//!   file under an entry's name is always whole. The one lock shared with
//!   creation is the map of blobs still queued, held for a lookup, an
//!   insert or a removal and never over a disk call. What the queue holds
//!   when the process is killed is lost and compiled again by the next run.
//! - The host refuses a blob of another adapter, driver or vkd3d-proton
//!   build (`D3D12_ERROR_ADAPTER_NOT_FOUND`, `D3D12_ERROR_DRIVER_VERSION_MISMATCH`,
//!   also for a blob it finds damaged) or of another description
//!   (`E_INVALIDARG`): vkd3d-proton's `d3d12_cached_pipeline_state_validate`.
//!   The pipeline is then created without it, the code counted, and the
//!   entry replaced.
//!   Under vkd3d-proton each such host has a folder of its own
//!   ([`vkd3d_host`]), so only a blob it finds damaged is refused there.
//! - Under vkd3d-proton a pipeline made without a library has a
//!   `VkPipelineCache` of its own, and its blob holds that cache's data and
//!   the pipeline's SPIR-V, while vkd3d-proton keeps no cache of its own
//!   ([`prepare_host`]); with its own cache a blob holds no driver data.
//! - The list of the title's creations (`created`) is appended to by the
//!   writer (at most every 20 s, from the sweep), and at the end.

#[cfg(windows)]
use std::collections::{BTreeMap, HashMap};
#[cfg(target_os = "linux")]
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
#[cfg(windows)]
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
#[cfg(target_os = "linux")]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Sender, channel};
#[cfg(windows)]
use std::sync::{Arc, Mutex, OnceLock};
#[cfg(target_os = "linux")]
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;

#[cfg(all(test, windows))]
#[path = "blobs/hardware_test.rs"]
mod hardware_test;
#[cfg(all(test, windows))]
#[path = "blobs/tests.rs"]
mod tests;

/// The cache's folder for pipelines: driver blob directories under it, the
/// lists of the title's creations (`super::created`) beside them.
static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps compiled pipelines and the lists of the title's creations in
/// `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    #[cfg(target_os = "linux")]
    if let Some(b) = crate::backend::backend() {
        b.pipeline_cache_set_dir(&dir);
    }
    let _ = DIR.set(dir);
}

/// The folder they are kept in, if any.
pub(crate) fn dir() -> Option<&'static PathBuf> {
    DIR.get()
}

/// The persistent properties of the device used to create native blobs.
#[derive(Clone, Copy)]
pub(crate) struct WindowsIdentity {
    pub(crate) adapter: [u8; 32],
    pub(crate) driver: u64,
    pub(crate) pix: bool,
}

static WINDOWS_IDENTITY: OnceLock<Option<WindowsIdentity>> = OnceLock::new();

/// Called once the native device and its capture mode have been selected.
pub(crate) fn set_windows_identity(identity: Option<WindowsIdentity>) {
    let _ = WINDOWS_IDENTITY.set(identity);
}

#[cfg(windows)]
enum Scope<'a> {
    NativeWindows(Option<WindowsIdentity>),
    Wine { pix: bool, vkd3d: Option<&'a str> },
}

#[cfg(windows)]
type Pending = Mutex<HashMap<String, Arc<[u8]>>>;

#[cfg(windows)]
struct Store {
    entries: Option<PathBuf>,
    /// Entries awaiting the writer, or retained for this process when the
    /// native device's identity could not be established.
    pending: Arc<Pending>,
}

#[cfg(windows)]
impl Store {
    fn new(root: &Path, scope: Scope<'_>) -> Self {
        let entries = match scope {
            Scope::NativeWindows(Some(identity)) => {
                let adapter = blake3::Hash::from_bytes(identity.adapter);
                let mode = if identity.pix { "pix" } else { "plain" };
                Some(root.join(format!("blobs-windows-v1-{adapter}-{:016x}-{mode}", identity.driver)))
            }
            Scope::NativeWindows(None) => None,
            Scope::Wine { pix: true, .. } => Some(root.join("blobs-pix")),
            Scope::Wine { pix: false, vkd3d: Some(host) } => Some(root.join(format!("blobs-{host}"))),
            Scope::Wine { pix: false, vkd3d: None } => Some(root.join("blobs")),
        };
        Self { entries, pending: Arc::default() }
    }

    fn on_disk(&self, name: &str) -> bool {
        if self.pending.lock().unwrap_or_else(|e| e.into_inner()).contains_key(name) {
            return true;
        }
        self.entries.as_ref().is_some_and(|dir| {
            std::fs::metadata(path_of(dir, name)).is_ok_and(|m| m.is_file() && m.len() > HEADER as u64)
        })
    }
}

#[cfg(windows)]
fn store() -> Option<&'static Store> {
    static STORE: OnceLock<Store> = OnceLock::new();
    let dir = DIR.get()?;
    if !blobs_on() {
        return None;
    }
    let native = if crate::host::on_wine() { None } else { Some(WINDOWS_IDENTITY.get()?) };
    Some(STORE.get_or_init(|| {
        let scope = match native {
            Some(identity) => Scope::NativeWindows(*identity),
            None => {
                let pix = crate::pix::capturing();
                let vkd3d = if pix { None } else { vkd3d_host() };
                Scope::Wine { pix, vkd3d }
            }
        };
        let store = Store::new(dir, scope);
        if let Some(entries) = &store.entries {
            tracing::debug!(folder = %entries.display(), "pipeline blobs: scoped entries");
        } else {
            tracing::warn!("pipeline blobs: the native adapter or driver identity is unavailable, blobs are kept in this process");
        }
        store
    }))
}

/// Whether compiled pipelines are kept on disk and loaded from there
/// (`LARP_PIPELINE_BLOBS=0` turns that off). Off, every pipeline is made
/// without a blob and none is kept, while the lists of the title's
/// creations are still read and written. Under Wine with Mesa RADV on
/// RDNA2, pipelines made from their blobs drew corrupted geometry and hung
/// the GPU where the same pipelines made anew did not (#732).
#[cfg(windows)]
fn blobs_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = blobs_switch(std::env::var("LARP_PIPELINE_BLOBS").ok().as_deref());
        if !on {
            tracing::info!("pipeline blobs: off (LARP_PIPELINE_BLOBS=0), every pipeline is made anew");
        }
        on
    })
}

/// `LARP_PIPELINE_BLOBS`: `0` or `off` turns the blobs off; unset or any
/// other value keeps them.
#[cfg(windows)]
fn blobs_switch(value: Option<&str>) -> bool {
    !value.map(str::trim).is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off"))
}

/// Under vkd3d-proton, what it takes a cached blob by, as 16 hex digits:
/// a hash of the blob header's version, vendor and device, its build, its
/// shader interface key and the driver's cache UUID
/// (`struct vkd3d_pipeline_blob`, `d3d12_cached_pipeline_state_validate`:
/// a blob that differs in one of them is refused), read from the blob of
/// a pipeline of our own (`crate::indirect::own_pipeline`). `None` on
/// Windows, where a blob's layout is the driver's own, and if that
/// pipeline or its blob is not to be had.
///
/// The entries of each such host are in a folder of their own, so a run
/// of one neither is refused the other's nor writes its own over them:
/// the interface key differs by `VKD3D_CONFIG` (`fault`,
/// `descriptor_qa_checks`) and by the extensions left to vkd3d-proton
/// (`VKD3D_DISABLE_EXTENSIONS`), the UUID by driver version. In one folder,
/// 818 compute pipelines of one run were refused the blobs an earlier run
/// of another interface key had written under their names, and compiled
/// for 5 s each at the load.
#[cfg(windows)]
fn vkd3d_host() -> Option<&'static str> {
    static HOST: OnceLock<Option<String>> = OnceLock::new();
    HOST.get_or_init(|| {
        if !crate::host::on_wine() {
            return None;
        }
        let Some(pso) = crate::indirect::own_pipeline() else {
            tracing::warn!("pipeline blobs: no pipeline of ours to read the host from, the entries are in `blobs`");
            return None;
        };
        // SAFETY: a live pipeline; the header is copied out before the blob is let go.
        let header = unsafe { pso.GetCachedBlob() }.ok().and_then(|blob| {
            // SAFETY: the blob's own bytes, alive until it is released.
            let bytes =
                unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) };
            // Version, vendor, device (12 bytes), a checksum of the
            // contents (4), then build, interface key and UUID (32).
            (bytes.len() >= 48).then(|| [&bytes[..12], &bytes[16..48]].concat())
        });
        let Some(header) = header else {
            tracing::warn!("pipeline blobs: no cached blob of our own pipeline to read the host from, the entries are in `blobs`");
            return None;
        };
        // FNV-1a, 64 bits.
        let hash = header.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
        let word = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap_or_default());
        let host = format!("{hash:016x}");
        tracing::info!(
            folder = %format!("blobs-{host}"),
            build = %format!("{:x}", word(12)),
            interface_key = %format!("{:x}", word(20)),
            cache_uuid = %header[28..44].iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "pipeline blobs: this host's entries (vkd3d-proton's build, its shader interface key and the driver's cache UUID)"
        );
        Some(host)
    })
    .as_deref()
}

/// Appends the title's creations the list on disk lacks
/// (`super::created::save`), and says so.
pub(crate) fn save_created() {
    match super::created::save() {
        Some(Ok((new, listed))) if new > 0 => {
            tracing::debug!(new, listed, "pipeline creations: listed for the next start")
        }
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline creations: the list for the next start is not saved"),
        _ => {}
    }
}

/// The option of vkd3d-proton's `VKD3D_CONFIG` that has it keep compiled
/// pipelines in the application's library.
#[cfg(windows)]
const APP_CACHE: &str = "pipeline_library_app_cache";

#[cfg(windows)]
pub(crate) fn prepare_host() {
    if DIR.get().is_none() || !crate::host::on_wine() {
        return;
    }
    let config = std::env::var("VKD3D_CONFIG").unwrap_or_default();
    if config.split([',', ';']).any(|o| o.trim() == APP_CACHE) {
        return;
    }
    let config = if config.trim().is_empty() { APP_CACHE.to_owned() } else { format!("{config},{APP_CACHE}") };
    // SAFETY: on Windows the standard library sets the variable under its
    // own lock with SetEnvironmentVariableW, which is safe to call while
    // other threads run; nothing holds a pointer into the environment.
    unsafe { std::env::set_var("VKD3D_CONFIG", &config) };
    tracing::info!(
        config,
        "vkd3d-proton: keeps compiled pipelines in their cached blobs, not in a cache of its own"
    );
}

#[cfg(target_os = "linux")]
pub(crate) fn prepare_host() {
    if let (Some(dir), Some(b)) = (DIR.get(), crate::backend::backend()) {
        b.pipeline_cache_set_dir(dir);
    }
}

/// Host pipelines made, and created from their blobs, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);

/// The pipeline creations running now: thread, what (load, make), the
/// pipeline, and since when (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Names the pipeline this thread makes next: its shaders.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// The pipeline this thread is making ([`label`]).
fn label_now() -> String {
    LABEL.with(|l| l.borrow().clone())
}

/// A creation of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64, #[allow(dead_code)] larp_tracy::Zone);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    let zone = larp_tracy::Zone::at(match what {
        "load" => larp_tracy::location!("pipeline: load"),
        _ => larp_tracy::location!("pipeline: create"),
    });
    zone.text(format_args!("{label}"));
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since, zone)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the pipeline creations
/// running at that moment.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipelines: ");
    let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
    if calls.is_empty() {
        text.push_str("no creation running");
    }
    for (i, (thread, what, name, since)) in calls.iter().enumerate() {
        let _ = write!(
            text,
            "{}{what} of {name} running for {:.1} ms on thread {thread}",
            if i == 0 { "" } else { ", " },
            now.saturating_sub(*since) as f64 / 1000.0
        );
    }
    text
}

/// A pipeline's name on disk: the hash of what its host
/// description holds.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().copied()).chain([state.as_bytes()]) {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

/// The entry's file for the pipeline named `name` ([`name`], 32 hex
/// digits).
#[cfg(windows)]
fn path_of(dir: &Path, name: &str) -> PathBuf {
    let split = name.len().min(2);
    dir.join(&name[..split]).join(&name[split..])
}

#[cfg(windows)]
const TAG: &[u8; 8] = b"VICBLOB1";
#[cfg(windows)]
const HEADER: usize = 8 + 8 + 16;

#[cfg(windows)]
fn header(blob: &[u8]) -> [u8; HEADER] {
    let mut header = [0u8; HEADER];
    header[..8].copy_from_slice(TAG);
    header[8..16].copy_from_slice(&(blob.len() as u64).to_le_bytes());
    header[16..].copy_from_slice(&blake3::hash(blob).as_bytes()[..16]);
    header
}

thread_local! {
    /// This thread makes a pipeline only for its blob ([`unless_on_disk`]),
    /// and whether [`pipeline`] passed one over because it had one.
    static WARMING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
    /// This thread is making a pipeline a title thread waited for
    /// ([`in_play`]).
    static IN_PLAY_NOW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `make`'s result and whether it was passed over: with `warming`, a
/// graphics or mesh pipeline [`pipeline`] is asked for on this thread
/// meanwhile is not created if its entry is on disk or queued for the
/// writer ([`Store::on_disk`]); `make` then sees the creation fail, and says
/// nothing of it ([`passed_over`]). For a pipeline made at the menu for
/// its blob alone (`super::make`): at a start after the first, every one.
pub(crate) fn unless_on_disk<T>(warming: bool, make: impl FnOnce() -> T) -> (T, bool) {
    WARMING.set((warming, false));
    let made = make();
    let (_, passed) = WARMING.replace((false, false));
    (made, passed)
}

/// Whether [`pipeline`] passed over the creation it was last asked for on
/// this thread ([`unless_on_disk`]): not a failure, and not to be tried
/// another way.
pub(crate) fn passed_over() -> bool {
    WARMING.get().1
}

/// Runs `f` counting the pipelines it creates as in play: made by a title
/// thread that waited for them ([`super::make::wait_for`]).
pub(crate) fn in_play<R>(f: impl FnOnce() -> R) -> R {
    /// Puts the thread's earlier state back, also if `f` unwinds.
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            IN_PLAY_NOW.with(|now| now.set(self.0));
        }
    }
    let _restore = Restore(IN_PLAY_NOW.with(|now| now.replace(true)));
    f()
}

/// Counts a creation towards the in-play split when this thread is in
/// [`in_play`]: with its blob or compiled without one, and the time in the
/// driver's creation call.
fn note_in_play(from_blob: bool, driver: Duration) {
    if !IN_PLAY_NOW.with(std::cell::Cell::get) {
        return;
    }
    let counts = if from_blob {
        &COUNTS.in_play_from_blob
    } else {
        &COUNTS.in_play_compiled
    };
    counts.add(driver);
}

#[cfg(windows)]
enum Found {
    Blob(Arc<[u8]>),
    Absent,
    Damaged,
}

/// The entry named `name`: still in the writer's queue, or on disk.
#[cfg(windows)]
fn read(store: &Store, name: &str) -> Found {
    if let Some(blob) = store.pending.lock().unwrap_or_else(|e| e.into_inner()).get(name) {
        return Found::Blob(blob.clone());
    }
    let Some(dir) = &store.entries else { return Found::Absent };
    let _zone = larp_tracy::zone!("pipeline blob: read");
    let began = Instant::now();
    let bytes = std::fs::read(path_of(dir, name));
    let found = match bytes {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Found::Absent,
        Err(_) => Found::Damaged,
        Ok(bytes) => {
            let whole = bytes.len() > HEADER
                && &bytes[..8] == TAG
                && u64::from_le_bytes(bytes[8..16].try_into().unwrap_or_default()) == (bytes.len() - HEADER) as u64
                && bytes[16..HEADER] == blake3::hash(&bytes[HEADER..]).as_bytes()[..16];
            if whole { Found::Blob(Arc::from(&bytes[HEADER..])) } else { Found::Damaged }
        }
    };
    COUNTS.read.add(began.elapsed());
    found
}

/// A time measured many times: how many, the total and the longest, in
/// microseconds.
struct Timed([AtomicU64; 3]);

impl Timed {
    const fn new() -> Timed {
        Timed([const { AtomicU64::new(0) }; 3])
    }

    fn add(&self, took: Duration) {
        let us = took.as_micros() as u64;
        self.0[0].fetch_add(1, Relaxed);
        self.0[1].fetch_add(us, Relaxed);
        self.0[2].fetch_max(us, Relaxed);
    }

    fn n(&self) -> u64 {
        self.0[0].load(Relaxed)
    }

    /// "<n> in <total> ms, longest <longest> ms".
    fn text(&self) -> String {
        let ms = |i: usize| self.0[i].load(Relaxed) as f64 / 1e3;
        format!("{} in {:.1} ms, longest {:.1} ms", self.n(), ms(1), ms(2))
    }
}

/// The kinds of pipeline [`pipeline`] is given.
const KINDS: [&str; 3] = ["compute", "graphics", "mesh"];

struct Counts {
    /// Pipelines whose entry was not on disk, was damaged, or was refused
    /// by the host (and created without it).
    absent: AtomicU64,
    damaged: AtomicU64,
    /// Entries written, and their bytes (header included); writes that
    /// failed; `GetCachedBlob` calls that failed.
    written: AtomicU64,
    written_bytes: AtomicU64,
    write_failed: AtomicU64,
    blob_failed: AtomicU64,
    /// Entries in the writer's queue now, and the most at once.
    queue: AtomicU64,
    queue_peak: AtomicU64,
    write: Timed,
    get_blob: Timed,
    read: Timed,
    /// Creation by kind ([`KINDS`]): with a blob (accepted), and without.
    with_blob: [Timed; 3],
    without: [Timed; 3],
    /// Creation by a title thread that waited for it ([`in_play`]): with its
    /// blob, and compiled without one.
    in_play_from_blob: Timed,
    in_play_compiled: Timed,
    /// The bytes of the blobs pipelines were created with, by kind: what a
    /// pipeline kept alive holds on the host's side is about its blob.
    blob_bytes: [AtomicU64; 3],
}

static COUNTS: Counts = Counts {
    absent: AtomicU64::new(0),
    damaged: AtomicU64::new(0),
    written: AtomicU64::new(0),
    written_bytes: AtomicU64::new(0),
    write_failed: AtomicU64::new(0),
    blob_failed: AtomicU64::new(0),
    queue: AtomicU64::new(0),
    queue_peak: AtomicU64::new(0),
    write: Timed::new(),
    get_blob: Timed::new(),
    read: Timed::new(),
    with_blob: [const { Timed::new() }; 3],
    without: [const { Timed::new() }; 3],
    in_play_from_blob: Timed::new(),
    in_play_compiled: Timed::new(),
    blob_bytes: [const { AtomicU64::new(0) }; 3],
};

/// In-play creations of one kind (with a blob or compiled without one), with
/// the time in the driver's creation call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct InPlay {
    pub(crate) n: u64,
    pub(crate) total_ms: f64,
    pub(crate) longest_ms: f64,
}

/// In-play creations from their blob and compiled without one ([`in_play`]).
pub(crate) fn in_play_counts() -> (InPlay, InPlay) {
    let one = |timed: &Timed| InPlay {
        n: timed.n(),
        total_ms: timed.0[1].load(Relaxed) as f64 / 1e3,
        longest_ms: timed.0[2].load(Relaxed) as f64 / 1e3,
    };
    (one(&COUNTS.in_play_from_blob), one(&COUNTS.in_play_compiled))
}

/// Blobs the host refused at creation, by result code.
static REFUSED: Mutex<BTreeMap<i32, u64>> = Mutex::new(BTreeMap::new());

/// Pipelines not created because their entry was there ([`unless_on_disk`]).
pub(crate) static PASSED_OVER: AtomicU64 = AtomicU64::new(0);

/// The pipeline named `name`, of `kind`: by `create` with its cached blob
/// if there is one, else (or if the host refuses it) by `create(None)`,
/// its blob then queued for the writer. Returned at once in every case.
#[cfg(windows)]
pub(crate) fn pipeline(
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    pipeline_in(store(), name, kind, create, cached_blob)
}

#[cfg(windows)]
fn pipeline_in<T>(
    store: Option<&Store>,
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<T>,
    cached_blob: impl FnOnce(&T) -> windows::core::Result<Arc<[u8]>>,
) -> windows::core::Result<T> {
    if WARMING.get().0 && kind != "compute" && store.is_some_and(|store| store.on_disk(name)) {
        WARMING.set((true, true));
        PASSED_OVER.fetch_add(1, Relaxed);
        return Err(windows::core::Error::from(windows::Win32::Foundation::E_ABORT));
    }
    let kind = KINDS.iter().position(|&k| k == kind).unwrap_or(KINDS.len() - 1);
    let began = Instant::now();
    let (found, replace) = match store.map_or(Found::Absent, |store| read(store, name)) {
        Found::Blob(blob) => {
            let created = Instant::now();
            let made = {
                let _call = call("load", name);
                create(Some(&blob))
            };
            match made {
                Ok(pso) => {
                    let driver = created.elapsed();
                    COUNTS.with_blob[kind].add(driver);
                    note_in_play(true, driver);
                    COUNTS.blob_bytes[kind].fetch_add(blob.len() as u64, Relaxed);
                    LOADED.fetch_add(1, Relaxed);
                    crate::host::trail(|| {
                        format!(
                            "pipeline blobs: created {} from its blob in {:.1} ms",
                            label_now(),
                            began.elapsed().as_secs_f64() * 1e3
                        )
                    });
                    return Ok(pso);
                }
                Err(e) => {
                    let first = {
                        let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
                        let first = refused.is_empty();
                        *refused.entry(e.code().0).or_default() += 1;
                        first
                    };
                    if first {
                        tracing::debug!(
                            error = %e,
                            "pipeline blobs: the host refused a cached blob (another driver, adapter or vkd3d-proton \
                             build, or a damaged blob), the pipeline is made without it and its entry replaced; the \
                             counts line has them by code"
                        );
                    }
                    (format!("its blob refused: {e}"), true)
                }
            }
        }
        Found::Absent => {
            COUNTS.absent.fetch_add(1, Relaxed);
            ("no blob".to_owned(), false)
        }
        Found::Damaged => {
            COUNTS.damaged.fetch_add(1, Relaxed);
            ("its blob damaged".to_owned(), true)
        }
    };
    let created = Instant::now();
    let pso = {
        let _call = call("make", name);
        create(None)?
    };
    let driver = created.elapsed();
    COUNTS.without[kind].add(driver);
    note_in_play(false, driver);
    MADE.fetch_add(1, Relaxed);
    crate::host::trail(|| {
        format!(
            "pipeline blobs: made {} in {:.1} ms ({found})",
            label_now(),
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    let Some(store) = store else { return Ok(pso) };
    let asked = Instant::now();
    let getting = larp_tracy::zone!("pipeline blob: get from the host");
    let blob = cached_blob(&pso);
    drop(getting);
    COUNTS.get_blob.add(asked.elapsed());
    match blob {
        Ok(blob) if !blob.is_empty() => keep(store, name, blob, replace),
        Ok(_) => {
            COUNTS.blob_failed.fetch_add(1, Relaxed);
        }
        Err(e) => {
            if COUNTS.blob_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, "pipeline blobs: the host gave none for a pipeline, it is compiled again by the next run");
            }
        }
    }
    Ok(pso)
}

#[cfg(target_os = "linux")]
const VK_CACHE_FILE: &str = "vk-pipeline-cache.bin";
#[cfg(target_os = "linux")]
const VK_WARMED_FILE: &str = "vk-warmed-names.txt";
#[cfg(target_os = "linux")]
static LINUX_WARMED: OnceLock<RwLock<HashSet<String>>> = OnceLock::new();
#[cfg(target_os = "linux")]
static LINUX_WARMED_DIRTY: AtomicBool = AtomicBool::new(false);

#[cfg(target_os = "linux")]
fn vk_cache_uuid_hex() -> Option<String> {
    crate::backend::backend().and_then(|b| b.pipeline_cache_uuid_hex())
}

#[cfg(target_os = "linux")]
fn vk_cache_path(dir: &Path, uuid_hex: Option<&str>) -> PathBuf {
    match uuid_hex {
        Some(u) if !u.is_empty() => dir.join(format!("vk-pipeline-cache-{u}.bin")),
        _ => dir.join(VK_CACHE_FILE),
    }
}

#[cfg(target_os = "linux")]
fn vk_warmed_path(dir: &Path, uuid_hex: Option<&str>) -> PathBuf {
    match uuid_hex {
        Some(u) if !u.is_empty() => dir.join(format!("vk-warmed-names-{u}.txt")),
        _ => dir.join(VK_WARMED_FILE),
    }
}

#[cfg(target_os = "linux")]
fn vk_cache_file_matches(path: &Path, uuid_hex: Option<&str>) -> bool {
    use std::io::Read;
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    if file.metadata().is_err_and(|_| true) || file.metadata().is_ok_and(|m| m.len() <= 32) {
        return false;
    }
    let mut hdr = [0u8; 32];
    if file.read_exact(&mut hdr).is_err() {
        return false;
    }
    if u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) != 1 {
        return false;
    }
    if let Some(expected) = uuid_hex.filter(|s| s.len() == 32) {
        let mut got = String::with_capacity(32);
        for &b in &hdr[16..32] {
            use std::fmt::Write as _;
            let _ = write!(got, "{b:02x}");
        }
        return got == expected;
    }
    true
}

#[cfg(target_os = "linux")]
fn vk_cache_valid_for(dir: &Path, uuid_hex: Option<&str>) -> bool {
    let primary = vk_cache_path(dir, uuid_hex);
    if vk_cache_file_matches(&primary, uuid_hex) {
        return true;
    }
    uuid_hex.is_some() && vk_cache_file_matches(&dir.join(VK_CACHE_FILE), uuid_hex)
}

#[cfg(target_os = "linux")]
fn load_warmed_names_from_uuid(dir: &Path, expected_build: &str, uuid_hex: Option<&str>) -> HashSet<String> {
    let path = vk_warmed_path(dir, uuid_hex);
    if !vk_cache_valid_for(dir, uuid_hex) {
        let _ = std::fs::remove_file(&path);
        return HashSet::new();
    }
    let Ok(text) = std::fs::read_to_string(&path) else {
        return HashSet::new();
    };
    let mut lines = text.lines();
    let Some(first) = lines.next() else {
        let _ = std::fs::remove_file(&path);
        return HashSet::new();
    };
    if first.trim().strip_prefix("#build=") != Some(expected_build) {
        let _ = std::fs::remove_file(&path);
        return HashSet::new();
    }
    lines.map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned).collect()
}

#[cfg(target_os = "linux")]
fn load_warmed_names_from(dir: &Path, expected_build: &str) -> HashSet<String> {
    load_warmed_names_from_uuid(dir, expected_build, vk_cache_uuid_hex().as_deref())
}

#[cfg(target_os = "linux")]
fn save_warmed_names_to_uuid(dir: &Path, build_hex: &str, names: &HashSet<String>, uuid_hex: Option<&str>) -> std::io::Result<()> {
    use std::io::Write;
    let path = vk_warmed_path(dir, uuid_hex);
    if !vk_cache_valid_for(dir, uuid_hex) {
        let _ = std::fs::remove_file(&path);
        return Ok(());
    }
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!("vk-warmed-names.{}.tmp", std::process::id()));
    let written = (|| -> std::io::Result<()> {
        let mut writer = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        writer.write_all(b"#build=")?;
        writer.write_all(build_hex.as_bytes())?;
        writer.write_all(b"\n")?;
        for name in names {
            writer.write_all(name.as_bytes())?;
            writer.write_all(b"\n")?;
        }
        writer.flush()?;
        drop(writer);
        std::fs::rename(&tmp, &path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

#[cfg(target_os = "linux")]
fn save_warmed_names_to(dir: &Path, build_hex: &str, names: &HashSet<String>) -> std::io::Result<()> {
    save_warmed_names_to_uuid(dir, build_hex, names, vk_cache_uuid_hex().as_deref())
}

#[cfg(target_os = "linux")]
fn linux_warmed() -> &'static RwLock<HashSet<String>> {
    LINUX_WARMED.get_or_init(|| {
        let build_hex = crate::shader_cache::build_hash_hex();
        RwLock::new(DIR.get().map_or_else(HashSet::new, |d| load_warmed_names_from(d, build_hex)))
    })
}

#[cfg(target_os = "linux")]
fn linux_on_disk(name: &str) -> bool {
    linux_warmed().read().unwrap_or_else(|e| e.into_inner()).contains(name)
}

#[cfg(target_os = "linux")]
pub(crate) fn linux_key_warmed(key: &str) -> bool {
    linux_on_disk(key)
}

#[cfg(target_os = "linux")]
pub(crate) fn linux_count_passed_over() {
    PASSED_OVER.fetch_add(1, Relaxed);
}

#[cfg(target_os = "linux")]
pub(crate) fn linux_note_warmed(name: &str) {
    let set = linux_warmed();
    if set.read().unwrap_or_else(|e| e.into_inner()).contains(name) {
        return;
    }
    if set.write().unwrap_or_else(|e| e.into_inner()).insert(name.to_owned()) {
        LINUX_WARMED_DIRTY.store(true, Relaxed);
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn linux_note_key_warmed(key: &str) {
    linux_note_warmed(key);
    if MADE.fetch_add(1, Relaxed) & 1023 == 0 {
        save_soon();
    }
}

#[cfg(target_os = "linux")]
fn flush_linux_cache() {
    if let Some(b) = crate::backend::backend() {
        b.pipeline_cache_flush();
    }
    if !LINUX_WARMED_DIRTY.swap(false, Relaxed) {
        return;
    }
    let Some(dir) = DIR.get() else { return };
    let build_hex = crate::shader_cache::build_hash_hex();
    let snapshot: HashSet<String> = linux_warmed().read().unwrap_or_else(|e| e.into_inner()).clone();
    if let Err(e) = save_warmed_names_to(dir, build_hex, &snapshot) {
        LINUX_WARMED_DIRTY.store(true, Relaxed);
        tracing::warn!(error = %e, "pipeline blobs: failed to save vk-warmed-names.txt");
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn pipeline(
    name: &str,
    kind: &str,
    create: impl FnOnce() -> larp_gpu_abi::BackendResult<larp_gpu_abi::PipelineId>,
) -> larp_gpu_abi::BackendResult<larp_gpu_abi::PipelineId> {
    if WARMING.get().0 && linux_on_disk(name) {
        WARMING.set((true, true));
        PASSED_OVER.fetch_add(1, Relaxed);
        return Err(larp_gpu_abi::BackendError::Other("passed over".into()));
    }
    let kind = KINDS.iter().position(|&k| k == kind).unwrap_or(KINDS.len() - 1);
    let began = Instant::now();
    let pso = {
        let _call = call("make", name);
        create()?
    };
    let elapsed = began.elapsed();
    if elapsed.as_secs() >= 5 {
        tracing::info!(ms = elapsed.as_millis() as u64, shader = %label_now(), "pipeline blobs: slow compile");
    }
    COUNTS.without[kind].add(elapsed);
    note_in_play(false, elapsed);
    MADE.fetch_add(1, Relaxed);
    linux_note_warmed(name);
    save_soon();
    crate::host::trail(|| {
        format!("pipeline blobs: made {} in {:.1} ms", label_now(), elapsed.as_secs_f64() * 1e3)
    });
    Ok(pso)
}

#[cfg(windows)]
fn cached_blob(pso: &ID3D12PipelineState) -> windows::core::Result<Arc<[u8]>> {
    // SAFETY: a live pipeline; the blob is copied out before it is released.
    let blob = unsafe { pso.GetCachedBlob()? };
    let size = unsafe { blob.GetBufferSize() };
    if size == 0 {
        return Ok(Arc::from([]));
    }
    // SAFETY: the nonempty blob owns these bytes until it is released.
    let bytes = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), size) };
    Ok(Arc::from(bytes))
}

/// What the writer is given.
enum Job {
    /// An entry: written unless one is there already, or over it
    /// (`replace`: the one there was refused or damaged).
    #[cfg(windows)]
    Entry { dir: PathBuf, pending: Arc<Pending>, name: String, blob: Arc<[u8]>, replace: bool },
    /// The list of the title's creations, and the counts' line after it.
    Created,
}

/// Publishes the blob for this process and, when scoped, for later runs.
#[cfg(windows)]
fn keep(store: &Store, name: &str, blob: Arc<[u8]>, replace: bool) {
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
fn forget(pending: &Pending, name: &str, blob: &Arc<[u8]>) {
    let mut pending = pending.lock().unwrap_or_else(|e| e.into_inner());
    if pending.get(name).is_some_and(|entry| Arc::ptr_eq(entry, blob)) {
        pending.remove(name);
    }
    COUNTS.queue.fetch_sub(1, Relaxed);
}

fn send(job: Job) -> bool {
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
                        save_created();
                        #[cfg(target_os = "linux")]
                        flush_linux_cache();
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
fn write(dir: &Path, name: &str, blob: &[u8], replace: bool) {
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

static SAVE_LAST: AtomicU64 = AtomicU64::new(0);
static SAVE_WRITTEN: AtomicU64 = AtomicU64::new(0);

/// Called once a second by the host's sweep: at most
/// every 20 s, when the title created pipelines the list lacks or
/// entries were written since the last time, the writer appends to the
/// list and says the counts.
pub(crate) fn save_soon() {
    #[cfg(windows)]
    let interval_ms: u64 = 20_000;
    #[cfg(target_os = "linux")]
    let interval_ms: u64 = {
        const INTERVAL_MS: u64 = 60_000;
        const BULK_WARM_INTERVAL_MS: u64 = 300_000;
        if super::make::is_bulk_warming() {
            BULK_WARM_INTERVAL_MS
        } else {
            INTERVAL_MS
        }
    };
    let now = crate::host::now_ms();
    let prev = SAVE_LAST.load(Relaxed);
    if now < prev + interval_ms {
        return;
    }
    #[cfg(windows)]
    let written = COUNTS.written.load(Relaxed);
    #[cfg(target_os = "linux")]
    let written = MADE.load(Relaxed);
    if !super::created::waiting() && SAVE_WRITTEN.load(Relaxed) == written {
        return;
    }
    if SAVE_LAST.compare_exchange(prev, now, Relaxed, Relaxed).is_err() {
        return;
    }
    SAVE_WRITTEN.store(written, Relaxed);
    send(Job::Created);
}

#[cfg(target_os = "linux")]
pub(crate) fn flush_now_async() {
    let now = crate::host::now_ms();
    SAVE_LAST.store(now, Relaxed);
    SAVE_WRITTEN.store(MADE.load(Relaxed), Relaxed);
    send(Job::Created);
}

/// At the end (`end_title`): waits up to 2 s for the
/// writer's queue to be written, then says the counts.
pub(crate) fn end() {
    let began = Instant::now();
    while COUNTS.queue.load(Relaxed) > 0 && began.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(10));
    }
    #[cfg(target_os = "linux")]
    flush_linux_cache();
    say("the end");
}

/// The counts' line, said `at` a save of the list, the end, or the
/// diagnostics report.
fn say(at: &str) {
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

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    fn test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("larp-blobs-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_valid_vk_cache(dir: &Path) {
        let mut bytes = vec![0u8; 64];
        bytes[0..4].copy_from_slice(&32u32.to_le_bytes());
        bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        std::fs::write(dir.join(VK_CACHE_FILE), bytes).unwrap();
    }

    #[test]
    fn warmed_names_round_trip_with_valid_vk_cache() {
        let dir = test_dir("roundtrip");
        write_valid_vk_cache(&dir);
        let names: HashSet<String> = ["aaaa1111bbbb2222", "cccc3333dddd4444"].into_iter().map(str::to_owned).collect();
        save_warmed_names_to(&dir, "build_v1", &names).unwrap();
        assert!(dir.join(VK_WARMED_FILE).is_file());
        assert!(!dir.join("vk-warmed-names.txt.tmp").exists());
        let loaded = load_warmed_names_from(&dir, "build_v1");
        assert_eq!(loaded, names);
        assert!(load_warmed_names_from(&dir, "build_v2").is_empty());
        assert!(!dir.join(VK_WARMED_FILE).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn warmed_names_invalidated_when_vk_cache_missing_or_invalid() {
        let dir = test_dir("invalidate");
        std::fs::write(dir.join(VK_WARMED_FILE), "#build=b1\ndeadbeef01234567\n").unwrap();
        assert!(load_warmed_names_from(&dir, "b1").is_empty());
        assert!(!dir.join(VK_WARMED_FILE).exists());

        std::fs::write(dir.join(VK_CACHE_FILE), vec![0u8; 16]).unwrap();
        std::fs::write(dir.join(VK_WARMED_FILE), "#build=b1\ndeadbeef01234567\n").unwrap();
        assert!(load_warmed_names_from(&dir, "b1").is_empty());
        assert!(!dir.join(VK_WARMED_FILE).exists());

        let mut bad_ver = vec![0u8; 64];
        bad_ver[4..8].copy_from_slice(&2u32.to_le_bytes());
        std::fs::write(dir.join(VK_CACHE_FILE), bad_ver).unwrap();
        std::fs::write(dir.join(VK_WARMED_FILE), "#build=b1\ndeadbeef01234567\n").unwrap();
        assert!(load_warmed_names_from(&dir, "b1").is_empty());
        assert!(!dir.join(VK_WARMED_FILE).exists());

        let names: HashSet<String> = ["should_not_write".to_owned()].into_iter().collect();
        save_warmed_names_to(&dir, "b1", &names).unwrap();
        assert!(!dir.join(VK_WARMED_FILE).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compute_pipeline_passed_over_when_warmed() {
        let name = "compute_warm_skip_test_0001";
        linux_note_warmed(name);
        let before = PASSED_OVER.load(Relaxed);
        let mut called = false;
        let (res, passed) = unless_on_disk(true, || {
            let r = pipeline(name, "compute", || {
                called = true;
                Ok(larp_gpu_abi::PipelineId::from_parts(1, 1))
            });
            assert!(passed_over());
            r
        });
        assert!(res.is_err());
        assert!(passed);
        assert!(!called);
        assert!(PASSED_OVER.load(Relaxed) > before);

        let (res2, passed2) = unless_on_disk(false, || {
            pipeline(name, "compute", || {
                called = true;
                Ok(larp_gpu_abi::PipelineId::from_parts(1, 1))
            })
        });
        assert!(res2.is_ok());
        assert!(!passed2);
        assert!(called);
    }
}

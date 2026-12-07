#[allow(unused_imports)]
use super::*;

pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

pub(crate) fn use_class(state: u32) -> u32 {
    state
}

pub(crate) fn legal_for(_flags: u32, state: u32) -> u32 {
    pc_state(state)
}

pub(crate) fn submissions() -> (u64, u64) {
    (STARTED.load(Ordering::Relaxed), FINISHED.load(Ordering::Relaxed))
}

pub(crate) fn started() -> u64 {
    STARTED.load(Ordering::Relaxed)
}

pub(crate) fn finished() -> u64 {
    FINISHED.load(Ordering::Acquire)
}

pub(crate) fn now_ms() -> u64 {
    START_TIME.get_or_init(Instant::now).elapsed().as_millis() as u64
}

pub(crate) fn now_us() -> u64 {
    START_TIME.get_or_init(Instant::now).elapsed().as_micros() as u64
}

pub(crate) fn tick() {
    TICK.fetch_add(1, Ordering::Relaxed);
    if crate::capture::dump_frame_active() {
        crate::capture::begin_dump_frame(crate::frame::current());
    } else if crate::capture::is_dumping_now() {
        crate::capture::flush_dump_frame();
    }
}

pub(crate) fn moment() -> u64 {
    now_ms()
}

pub(crate) fn fresh_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

pub(crate) fn note_used(used: &AtomicU64) {
    used.store(now_ms(), Ordering::Relaxed);
}

pub(crate) fn long_ago(moment: u64, ms: u64, _frames: u64) -> bool {
    now_ms().saturating_sub(moment) >= ms
}

pub(crate) fn thread_id() -> u32 {
    crate::os::current_tid()
}

pub(crate) fn available_physical_ram() -> Option<u64> {
    let bytes = crate::os::avail_ram_bytes();
    (bytes > 0).then_some(bytes)
}

pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    match avail_phys {
        Some(b) if b < (2 << 30) => 2_000,
        Some(b) if b < (4 << 30) => 5_000,
        _ => 15_000,
    }
}

pub(crate) fn host_ram_ok() -> bool {
    static FLOOR_MB: OnceLock<u64> = OnceLock::new();
    let floor_mb = *FLOOR_MB.get_or_init(|| {
        std::env::var("LARP_HOST_RAM_FLOOR_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(768)
            .min(1 << 26)
    });
    floor_mb == 0 || available_physical_ram().map_or(true, |a| (a >> 20) >= floor_mb)
}

pub(crate) fn d3d12_debug_on() -> bool {
    false
}

pub(crate) fn d3d12_gbv_on() -> bool {
    false
}

pub(crate) fn private_bytes() -> u64 {
    crate::os::process_rss_bytes()
}

pub(crate) fn private_resident() -> u64 {
    crate::os::process_rss_bytes()
}

pub fn on_wine() -> bool {
    false
}

pub fn on_failure(report: fn(&str) -> !) {
    let _ = FAILURE_HOOK.set(report);
}

pub fn on_report(report: fn()) {
    let _ = REPORT_HOOK.set(report);
}

pub fn on_every_report(report: fn()) {
    let _ = EVERY_REPORT_HOOK.set(report);
}

pub fn on_frame_thread(start: fn()) {
    let _ = FRAME_THREAD_HOOK.set(start);
}

pub(crate) fn frame_thread() {
    if let Some(f) = FRAME_THREAD_HOOK.get() {
        f();
    }
}

pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let msg = format!("{what}");
    tracing::error!("{msg}");
    if let Some(f) = FAILURE_HOOK.get() {
        f(&msg);
    }
    panic!("host GPU failure: {msg}");
}

pub fn on_alt_enter(_switched: fn(bool)) {}

pub fn set_borderless(_on: bool) -> bool {
    false
}

pub fn alt_enter(_hwnd: *mut std::ffi::c_void, _message: u32, _wparam: usize, _lparam: isize) -> bool {
    if let Some(h) = host() {
        if let Some(sc) = h.swapchain.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|s| s.handle) {
            h.backend.swapchain_toggle_fullscreen(sc);
            return true;
        }
    }
    false
}

pub(crate) fn trail(what: impl FnOnce() -> String) {
    let mut q = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() >= 128 {
        q.pop_front();
    }
    q.push_back((now_us(), thread_id(), what()));
}

pub(crate) fn submitting_now() -> String {
    String::from("none")
}

pub(crate) fn removal_context() -> String {
    host()
        .and_then(|h| h.backend.device_removed_reason())
        .unwrap_or_else(|| "device healthy".to_owned())
}

pub(crate) fn log_removal_context() {
    tracing::warn!(context = %removal_context(), "host removal context");
}

pub(crate) fn names_on() -> bool {
    cfg!(feature = "diagnostics") || std::env::var_os("LARP_GPU_NAMES").is_some()
}

pub(crate) fn dred_on() -> bool {
    false
}

pub(crate) fn timing_run() -> bool {
    false
}

pub(super) const MAX_IN_FLIGHT: usize = 64;
pub(super) const PRESENT_SLOTS: usize = 3;
pub(super) const CARD_UPLOAD_RING_BYTES: u64 = 8 << 20;
pub(super) const CARD_UPLOAD_RING_MAX_BYTES: u64 = 32 << 20;
pub(super) static PRESENT_RING_FENCES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub(super) static PRESENT_RING_IDX: AtomicUsize = AtomicUsize::new(0);

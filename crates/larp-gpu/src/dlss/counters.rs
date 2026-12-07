#[allow(unused_imports)]
use super::*;

/// A context the title made.
pub(super) struct Context {
    pub(super) flags: u32,
    pub(super) max_render: [u32; 2],
    pub(super) max_upscale: [u32; 2],
    pub(super) feature: Mutex<Option<Arc<Feature>>>,
    /// Includes dispatches for which the title's list or inputs were unavailable.
    pub(super) dispatches: AtomicU64,
    /// What the last feature that could not be made was asked for (render
    /// and output size, auto exposure): not tried again as long as the
    /// title asks the same.
    pub(super) refused: Mutex<Option<([u32; 2], [u32; 2], bool)>>,
    /// Made for FSR: the runtime's side ([`crate::fsr`]); none, for DLSS.
    pub(super) fsr: Option<crate::fsr::Context>,
}

/// Since the start: features made and released, the detour's answers that
/// were not the title's.
pub(super) static CREATED: AtomicU64 = AtomicU64::new(0);
pub(super) static RELEASED: AtomicU64 = AtomicU64::new(0);
pub(super) static FORCED: AtomicU64 = AtomicU64::new(0);
/// Since the last report: evaluations, failed evaluations or creations,
/// resets asked, dispatches with nothing recorded (no host list or
/// resource), dispatches without an exposure texture, queries by type
/// (phase count, jitter, memory, other), and descriptions not known.
pub(super) static EVALUATED: AtomicU64 = AtomicU64::new(0);
pub(super) static FAILED: AtomicU64 = AtomicU64::new(0);
pub(super) static RESETS: AtomicU64 = AtomicU64::new(0);
pub(super) static SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(super) static NO_EXPOSURE: AtomicU64 = AtomicU64::new(0);
pub(super) static QUERIES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The last dispatch's render and output size.
pub(super) static SIZES: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
/// The jitter passed since the last report: x and y, least and most.
pub(super) static JITTER: Mutex<Option<[f32; 4]>> = Mutex::new(None);
/// Diagnostics: the pre-exposure passed since the last report, least and
/// most, and how many were not finite.
#[cfg(feature = "diagnostics")]
pub(super) static PRE_EXPOSURE: Mutex<Option<([f32; 2], u64)>> = Mutex::new(None);

/// Diagnostics: what a dispatch asks, as far as it stays the same from
/// frame to frame: the five resources (colour, depth, motion vectors,
/// exposure, output), the render and output sizes, a reset, and whether
/// the pre-exposure and the frame's time are finite and above 0.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Asked {
    pub(super) resources: [usize; 5],
    pub(super) sizes: [u32; 4],
    pub(super) reset: bool,
    pub(super) sound: [bool; 2],
}

/// Diagnostics: a line at each dispatch that asks something other than the
/// one before it ([`Asked`]), the first 200: the log then has the frame at
/// which the title changed a resource, asked a reset or passed a value no
/// evaluation can use (a picture that goes black and stays so after a
/// change of scene is one of these, or is not the upscaler's).
#[cfg(feature = "diagnostics")]
pub(super) fn asked(now: Asked, pre_exposure: f32, frame_ms: f32) {
    static LAST: Mutex<Option<Asked>> = Mutex::new(None);
    static SAID: AtomicU64 = AtomicU64::new(0);
    {
        let mut p = PRE_EXPOSURE.lock().unwrap_or_else(|e| e.into_inner());
        let p = p.get_or_insert(([f32::MAX, f32::MIN], 0));
        if pre_exposure.is_finite() {
            p.0 = [p.0[0].min(pre_exposure), p.0[1].max(pre_exposure)];
        } else {
            p.1 += 1;
        }
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last == Some(now) {
        return;
    }
    let first = last.is_none();
    *last = Some(now);
    drop(last);
    if first || SAID.fetch_add(1, Relaxed) >= 200 {
        return;
    }
    let [colour, depth, vectors, exposure, output] = now.resources;
    tracing::debug!(
        frame = crate::frame::current(),
        colour = format_args!("{colour:#x}"),
        depth = format_args!("{depth:#x}"),
        motion_vectors = format_args!("{vectors:#x}"),
        exposure = format_args!("{exposure:#x}"),
        output = format_args!("{output:#x}"),
        render = format_args!("{}x{}", now.sizes[0], now.sizes[1]),
        upscale = format_args!("{}x{}", now.sizes[2], now.sizes[3]),
        reset = now.reset,
        pre_exposure,
        frame_ms,
        "upscaler: a dispatch asks other than the one before it"
    );
}

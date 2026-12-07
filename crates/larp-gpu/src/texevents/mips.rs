use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// A load then a drop of a slot, or the reverse, this many frames apart
/// or fewer, is a reversal.
const REVERSAL: u64 = 120;
/// Events of a slot kept for its history.
const HISTORY: usize = 12;

/// The title's addresses (absolute) the counts read.
#[derive(Clone, Copy, Debug)]
pub struct Globals {
    /// `g_tex_mip_slots`: a pointer to the 16-byte slots.
    pub slots: usize,
    /// `g_tex_mip_class_table`: 56-byte classes.
    pub classes: usize,
    /// The three job limits (u32, 4 apart).
    pub limits: usize,
    /// `g_mem_stream_starved` (u8), `g_mem_stream_pressure` (u8),
    /// `g_mem_stream_pressure_reserve` (u64 bytes),
    /// `g_mem_stream_pool_used` (u64 bytes), `g_mem_stream_pool_budget`
    /// (u64 bytes), `g_frame_step_ms_q` (u32).
    pub starved: usize,
    pub pressure: usize,
    pub reserve: usize,
    pub used: usize,
    pub budget: usize,
    pub step: usize,
    /// The streaming tick's viewport (f32 field of view, f32 aspect,
    /// u32 width); four f32 (the projected scale at 3840x2160, the
    /// current viewport's, exp2(-mip bias) and its square); the
    /// samplers' global mip bias (f32).
    pub view: usize,
    pub scales: usize,
    pub mip_bias: usize,
    /// The streaming motion state (`tex_stream_motion_state_update_q`):
    /// +0x10 the speed (f32), +0x1D the byte that lets a rising band
    /// be lowered at speed, +0x30 the speed it is lowered from (f32).
    pub motion: usize,
}

static AT: std::sync::OnceLock<Globals> = std::sync::OnceLock::new();

/// The detours are placed; `at` the title's addresses.
pub fn hooked(at: Globals) {
    let _ = AT.set(at);
}

/// # Safety
/// `at` is a title address of a live `T`.
unsafe fn read<T: Copy>(at: usize) -> T {
    // SAFETY: as the caller says.
    unsafe { std::ptr::read_volatile(at as *const T) }
}

/// A slot's (texture, requested +12, last queued +13, resident +14).
fn slot(at: &Globals, index: u16) -> Option<(usize, u8, u8, u8)> {
    // SAFETY: the title's slot array pointer and, when set, its slots
    // (the index is the title's own).
    unsafe {
        let base = read::<usize>(at.slots);
        if base == 0 {
            return None;
        }
        let s = base + 16 * usize::from(index);
        Some((read::<usize>(s), read::<u8>(s + 12), read::<u8>(s + 13), read::<u8>(s + 14)))
    }
}

#[derive(Default)]
struct Slot {
    /// (frame, event): `+n` / `-n` a swap-in to n levels (a load, a
    /// drop), `=n` one with no change, `?n` asked for n.
    history: VecDeque<(u64, char, u8)>,
    /// The last swap-in's level, its direction (1 load, -1 drop) and
    /// frame.
    level: Option<u8>,
    direction: i8,
    changed: u64,
    /// Since the last line: swap-ins, reversals; since the start:
    /// reversals.
    swaps: u32,
    reversals: u32,
    reversals_all: u64,
    /// The texture's width, height, format (the title's code) and
    /// levels, from its `rage_tex_desc` at the last swap-in.
    shape: (u16, u16, u8, u8),
}

impl Slot {
    fn note(&mut self, frame: u64, what: char, level: u8) {
        if self.history.len() == HISTORY {
            self.history.pop_front();
        }
        self.history.push_back((frame, what, level));
    }
}

static SLOTS: Mutex<Option<HashMap<u16, Slot>>> = Mutex::new(None);

fn with_slot<R>(index: u16, f: impl FnOnce(&mut Slot) -> R) -> R {
    let mut g = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(HashMap::new).entry(index).or_default())
}

/// Counts since the last line.
#[derive(Clone, Copy)]
#[repr(usize)]
enum N {
    /// `tex_mip_job_add_entry_q`: asked; added, refused for the job's
    /// pages, refused for its ring; asks for more levels than the
    /// slot's last queued, for fewer.
    Asked,
    Added,
    AskPages,
    AskRing,
    AskMore,
    AskFewer,
    /// `tex_mip_request_eligible_q`: calls; refusals unforced by the
    /// fresh-load limit, the entry limit, the page limit, one job per
    /// texture; refusals with force (one job per texture).
    Eligible,
    RefusedFresh,
    RefusedEntries,
    RefusedPages,
    RefusedOneJob,
    RefusedForced,
    /// Swap-ins: loads, drops, no change.
    Loads,
    Drops,
    Same,
    /// Reversals of a slot.
    Reversals,
    /// `tex_stream_budget_lower_caps`: calls with a shortfall, the
    /// shortfall's bytes, the bytes the lowered caps save.
    LowerCalls,
    LowerShortfall,
    LowerSaved,
    /// `tex_stream_handle_release` of a live handle inside
    /// `tex_stream_records_expire_q` (a record timed out); elsewhere;
    /// `tex_stream_record_init_q` calls (records made).
    Expired,
    ReleasedElsewhere,
    RecordsMade,
    /// `tex_stream_owner_set_band` changes: to a finer band, to a
    /// coarser one (band 4, none, the coarsest).
    BandFiner,
    BandCoarser,
    /// Frames sampled; of them with the starved byte set, with
    /// pressure.
    Frames,
    StarvedFrames,
    PressureFrames,
    Count,
}

static C: [AtomicU64; N::Count as usize] = [const { AtomicU64::new(0) }; N::Count as usize];
/// The frame step's least and most over the frames sampled.
static STEP: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];
/// Frames sampled in which the title's speed was at or over the one
/// it lowers rising bands from, with the byte that lets it set; and
/// the greatest speed sampled, in thousandths.
static AT_SPEED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn add(n: N, v: u64) {
    C[n as usize].fetch_add(v, Relaxed);
}

/// `tex_mip_job_add_entry_q(job, texinfo, target, prio)` returned
/// `outcome`; `queued` is the slot's +13 byte before the call.
pub fn asked(texinfo: usize, target: u8, queued: u8, outcome: u32) {
    add(N::Asked, 1);
    add(
        match outcome {
            0 => N::Added,
            1 => N::AskPages,
            _ => N::AskRing,
        },
        1,
    );
    if target > queued {
        add(N::AskMore, 1);
    } else if target < queued {
        add(N::AskFewer, 1);
    }
    // SAFETY: the title's texinfo, alive through its own call.
    let index = unsafe { read::<u16>(texinfo + 6) };
    let frame = crate::frame::current();
    with_slot(index, |s| s.note(frame, '?', target));
}

/// The slot's +13 byte (last queued), before `tex_mip_job_add_entry_q`.
pub fn queued(texinfo: usize) -> u8 {
    let Some(at) = AT.get() else { return 0 };
    // SAFETY: the title's texinfo, alive through its own call.
    let index = unsafe { read::<u16>(texinfo + 6) };
    slot(at, index).map_or(0, |s| s.2)
}

/// `tex_mip_request_eligible_q(class, slot, job, target, force)`
/// returned `passed`.
pub fn eligible(class: u32, index: u16, job: usize, target: u8, force: bool, passed: bool) {
    add(N::Eligible, 1);
    if passed {
        return;
    }
    if force {
        add(N::RefusedForced, 1);
        return;
    }
    let Some(at) = AT.get() else { return };
    // SAFETY: the title's job, classes and limits, as the function
    // read them (`MipCounts::eligible`).
    let (fresh_n, entries, pages, limits, n) = unsafe {
        let job = |o: usize| read::<u32>(job + o);
        let limits = [read::<u32>(at.limits), read::<u32>(at.limits + 4), read::<u32>(at.limits + 8)];
        let n = (read::<u32>(at.classes + 56 * (class as usize & 0xFFF) + 4) >> 24) & 7;
        (job(0x90), job(0x70), job(0x74), limits, n)
    };
    let requested = slot(at, index).map_or(0, |s| s.1);
    let why = if (requested == 0 || n >= u32::from(target)) && fresh_n >= limits[0] {
        N::RefusedFresh
    } else if entries >= limits[1] {
        N::RefusedEntries
    } else if pages > limits[2] {
        N::RefusedPages
    } else {
        N::RefusedOneJob
    };
    add(why, 1);
}

/// `tex_mip_swap_in_levels(texinfo, entry)` returned: the slot's
/// texture took `wanted` levels.
pub fn swapped(texinfo: usize, wanted: u8) {
    let Some(at) = AT.get() else { return };
    // SAFETY: the title's texinfo, alive through its own call.
    let index = unsafe { read::<u16>(texinfo + 6) };
    let Some((texture, _, _, _)) = slot(at, index) else { return };
    // SAFETY: the slot's texture object (checked non-null), whose
    // `rage_tex_desc` is at +0x38.
    let shape = (texture != 0).then(|| unsafe {
        let d = texture + 0x38;
        (read::<u16>(d), read::<u16>(d + 2), read::<u8>(d + 7), read::<u8>(d + 10))
    });
    let frame = crate::frame::current();
    let reversed = with_slot(index, |s| {
        if let Some(shape) = shape {
            s.shape = shape;
        }
        s.swaps += 1;
        let direction: i8 = match s.level {
            Some(was) if wanted > was => 1,
            Some(was) if wanted < was => -1,
            _ => 0,
        };
        s.note(frame, ['-', '=', '+'][(direction + 1) as usize], wanted);
        s.level = Some(wanted);
        if direction == 0 {
            add(N::Same, 1);
            return false;
        }
        add(if direction > 0 { N::Loads } else { N::Drops }, 1);
        let reversed = s.direction == -direction && frame.saturating_sub(s.changed) <= REVERSAL;
        if reversed {
            s.reversals += 1;
            s.reversals_all += 1;
        }
        (s.direction, s.changed) = (direction, frame);
        reversed
    });
    if reversed {
        add(N::Reversals, 1);
    }
}

/// `tex_stream_budget_lower_caps(&saved, shortfall, lo, hi)`: `saved`
/// moved by `delta` bytes.
pub fn lowered(shortfall: i64, delta: i64) {
    if shortfall == 0 {
        return;
    }
    add(N::LowerCalls, 1);
    add(N::LowerShortfall, shortfall.unsigned_abs());
    add(N::LowerSaved, delta.unsigned_abs());
}

thread_local! {
    static EXPIRING: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// The calling thread enters (true) or leaves `tex_stream_records_expire_q`.
pub fn expiring(entering: bool) {
    EXPIRING.set(if entering { EXPIRING.get() + 1 } else { EXPIRING.get().saturating_sub(1) });
}

/// `tex_stream_handle_release(handle)` of a live handle.
pub fn released() {
    add(if EXPIRING.get() > 0 { N::Expired } else { N::ReleasedElsewhere }, 1);
}

/// `tex_stream_record_init_q` was called.
pub fn record_made() {
    add(N::RecordsMade, 1);
}

/// `tex_stream_owner_set_band(owner, band)` from band `old` (bands
/// 0..3, 3 the finest; 4 none).
pub fn band_set(old: u8, new: u8) {
    let rank = |b: u8| if b >= 4 { -1 } else { i32::from(b) };
    match rank(new).cmp(&rank(old)) {
        std::cmp::Ordering::Greater => add(N::BandFiner, 1),
        std::cmp::Ordering::Less => add(N::BandCoarser, 1),
        std::cmp::Ordering::Equal => {}
    }
}

/// Once a frame (the frame's first drain of the texture events): the
/// starved and pressure bytes and the frame step, sampled.
pub(crate) fn frame() {
    let Some(at) = AT.get() else { return };
    // SAFETY: the title's globals.
    let (starved, pressure, step) = unsafe { (read::<u8>(at.starved), read::<u8>(at.pressure), read::<u32>(at.step)) };
    add(N::Frames, 1);
    add(N::StarvedFrames, u64::from(starved != 0));
    add(N::PressureFrames, u64::from(pressure != 0));
    STEP[0].fetch_min(u64::from(step), Relaxed);
    STEP[1].fetch_max(u64::from(step), Relaxed);
    // SAFETY: the title's globals.
    let (speed, lets, from) =
        unsafe { (read::<f32>(at.motion + 0x10), read::<u8>(at.motion + 0x1D), read::<f32>(at.motion + 0x30)) };
    AT_SPEED[0].fetch_add(u64::from(lets == 1 && speed >= from), Relaxed);
    AT_SPEED[1].fetch_max((speed.max(0.0) * 1000.0) as u64, Relaxed);
}

/// The lines, at each report.
pub(crate) fn report(frames: f64) {
    let Some(at) = AT.get() else { return };
    let c: [u64; N::Count as usize] = std::array::from_fn(|i| C[i].swap(0, Relaxed));
    let per = |n: N| c[n as usize] as f64 / frames;
    let step = [STEP[0].swap(u64::MAX, Relaxed), STEP[1].swap(0, Relaxed)];
    // SAFETY: the title's globals.
    let (starved, pressure, reserve, used, budget, step_now) = unsafe {
        (
            read::<u8>(at.starved),
            read::<u8>(at.pressure),
            read::<u64>(at.reserve),
            read::<u64>(at.used),
            read::<u64>(at.budget),
            read::<u32>(at.step),
        )
    };
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let (changed, reversing, reversals, mut top) = {
        let mut g = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        let slots = g.get_or_insert_with(HashMap::new);
        let changed = slots.values().filter(|s| s.swaps > 0).count();
        let reversing = slots.values().filter(|s| s.reversals > 0).count();
        let reversals: u64 = slots.values().map(|s| u64::from(s.reversals)).sum();
        let mut top: Vec<(u16, u32, u64, (u16, u16, u8, u8), String)> = slots
            .iter()
            .filter(|(_, s)| s.reversals > 0)
            .map(|(&i, s)| {
                let history: Vec<String> = s.history.iter().map(|&(f, w, l)| format!("{w}{l}@{f}")).collect();
                (i, s.reversals, s.reversals_all, s.shape, history.join(" "))
            })
            .collect();
        for s in slots.values_mut() {
            s.swaps = 0;
            s.reversals = 0;
        }
        (changed, reversing, reversals, std::mem::take(&mut top))
    };
    top.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(b.2.cmp(&a.2)).then(a.0.cmp(&b.0)));
    tracing::debug!(
        "  mip slots: changed {changed} (swap-ins per frame: loads {:.1}, drops {:.1}, no change {:.1}); reversed \
             within {REVERSAL} frames {reversing} slots, {reversals} times; asks per frame {:.1} (added {:.1}, refused \
             for the job's pages {:.2}, its ring {:.2}; for more levels than last queued {:.1}, fewer {:.1}); \
             eligibility per frame {:.1}, refused unforced by the fresh-load limit {:.2}, the entry limit {:.2}, the \
             page limit {:.2}, one job per texture {:.2}, forced {:.2}",
        per(N::Loads),
        per(N::Drops),
        per(N::Same),
        per(N::Asked),
        per(N::Added),
        per(N::AskPages),
        per(N::AskRing),
        per(N::AskMore),
        per(N::AskFewer),
        per(N::Eligible),
        per(N::RefusedFresh),
        per(N::RefusedEntries),
        per(N::RefusedPages),
        per(N::RefusedOneJob),
        per(N::RefusedForced),
    );
    // SAFETY: the title's globals.
    let (view, scales, bias) = unsafe {
        (read::<[f32; 2]>(at.view), read::<[f32; 4]>(at.scales), read::<f32>(at.mip_bias))
    };
    // SAFETY: the same.
    let width = unsafe { read::<u32>(at.view + 8) };
    tracing::debug!(
        "  mip stream scales, as the title holds them now: viewport {width} wide, aspect {:.3}, field of view \
             {:.2}; projected scale {:.4} against {:.4} at 3840x2160 (the scan's distance scale {:.3}); the \
             samplers' global mip bias {bias:.3}, so the bands' scale {:.3}; the title's speed at or over the \
             one it lowers rising bands from ({:.2}) in {} of {} frames, the greatest {:.2}",
        view[1],
        view[0],
        scales[1],
        scales[0],
        if scales[0] != 0.0 { scales[1] / scales[0] } else { 0.0 },
        scales[3],
        // SAFETY: the title's global.
        unsafe { read::<f32>(at.motion + 0x30) },
        AT_SPEED[0].swap(0, Relaxed),
        c[N::Frames as usize],
        AT_SPEED[1].swap(0, Relaxed) as f64 / 1000.0,
    );
    tracing::debug!(
        "  mip stream memory: starved now {starved}, in {} of {} frames; pressure now {pressure}, in {} frames; \
             reserve {:.1} MB; pool used {:.1} MB of a budget of {:.1} MB; frame step {step_now} ms (least {}, most \
             {}); budget lowering per frame {:.2} calls, shortfall {:.2} MB, saved {:.2} MB; records timed out per \
             frame {:.1}, other handle releases {:.1}, records made {:.1}; owner band changes per frame finer {:.1}, \
             coarser {:.1}",
        c[N::StarvedFrames as usize],
        c[N::Frames as usize],
        c[N::PressureFrames as usize],
        mb(reserve),
        mb(used),
        mb(budget),
        if step[0] == u64::MAX { 0 } else { step[0] },
        step[1],
        per(N::LowerCalls),
        mb(c[N::LowerShortfall as usize]) / frames,
        mb(c[N::LowerSaved as usize]) / frames,
        per(N::Expired),
        per(N::ReleasedElsewhere),
        per(N::RecordsMade),
        per(N::BandFiner),
        per(N::BandCoarser),
    );
    for (index, reversals, all, (w, h, format, levels), history) in top.iter().take(16) {
        tracing::debug!(
            "  mip slot {index} reversed {reversals} times ({all} since the start): {w}x{h} format {format} {levels} \
                 levels; last events (+n load to n levels, -n drop, =n no change, ?n asked, @frame) {history}"
        );
    }
}

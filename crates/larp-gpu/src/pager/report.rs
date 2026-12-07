#[allow(unused_imports)]
use super::*;

/// The shortest time between two INFO lines of refused hand-outs.
pub(super) const REFUSALS_EVERY: std::time::Duration = std::time::Duration::from_secs(60);

/// Hand-outs refused for the title's budget and for room in the arena: how
/// many, and the bytes they asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Refused {
    pub(super) budget: u64,
    pub(super) budget_bytes: u64,
    pub(super) room: u64,
    pub(super) room_bytes: u64,
}

/// Hand-outs refused since the last INFO line about them, so a pool held at
/// its budget shows in the log of every build (the frame line below is DEBUG
/// only) without a line each frame (#375).
pub(super) struct Refusals {
    /// When the last line was said; `None` before the first.
    pub(super) said: Option<std::time::Instant>,
    pub(super) sum: Refused,
}

impl Refusals {
    pub(super) const fn new() -> Self {
        Self {
            said: None,
            sum: Refused { budget: 0, budget_bytes: 0, room: 0, room_bytes: 0 },
        }
    }

    /// Adds the refusals of one report. Returns the refusals to say now and
    /// the time since the last line (`None` for the first), at most once a
    /// [`REFUSALS_EVERY`]; the sums start again from zero once said.
    pub(super) fn note(
        &mut self,
        now: std::time::Instant,
        r: Refused,
    ) -> Option<(Refused, Option<std::time::Duration>)> {
        let sum = &mut self.sum;
        // Saturating: a garbage estimate must not panic a debug build.
        sum.budget = sum.budget.saturating_add(r.budget);
        sum.budget_bytes = sum.budget_bytes.saturating_add(r.budget_bytes);
        sum.room = sum.room.saturating_add(r.room);
        sum.room_bytes = sum.room_bytes.saturating_add(r.room_bytes);
        if sum.budget == 0 && sum.room == 0 {
            return None;
        }
        let since = self.said.map(|s| now.saturating_duration_since(s));
        if since.is_some_and(|d| d < REFUSALS_EVERY) {
            return None;
        }
        self.said = Some(now);
        Some((std::mem::take(&mut self.sum), since))
    }

    /// Whether refusals are summed but not said yet.
    pub(super) fn held(&self) -> bool {
        self.sum != Refused::default()
    }
}

/// Whether a report must take [`REFUSALS`]' lock: it has refusals (or their
/// bytes) to add, or some are held for a later line.
pub(super) fn must_note(r: Refused, held: bool) -> bool {
    held || r != Refused::default()
}

/// The INFO line of the refusals `r` said `since` the last (`None`: since
/// the start), with the title's pool's use and budget in bytes and where
/// the budget came from ([`budget_from`]).
pub(super) fn refusals_line(
    r: Refused,
    since: Option<std::time::Duration>,
    used: u64,
    budget: u64,
    from: &str,
) -> String {
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let since = since.map_or_else(
        || "since the start".to_owned(),
        |d| format!("in the last {} s", d.as_secs()),
    );
    let refusals = if r.budget == 1 { "refusal" } else { "refusals" };
    format!(
        "streamed memory: {} {refusals} of {:.1} MB in all for the title's budget and {} of {:.1} MB \
         for room in the arena {since} (in use {:.1} MB of a {:.1} MB budget, {from}); while \
         refused, the title may show lower-detail or missing streamed models and textures",
        r.budget,
        mb(r.budget_bytes),
        r.room,
        mb(r.room_bytes),
        mb(used),
        mb(budget),
    )
}

pub(super) static REFUSALS: Mutex<Refusals> = Mutex::new(Refusals::new());
/// [`Refusals::held`] as of the last report, so a report with nothing
/// refused and nothing held skips the lock.
pub(super) static REFUSALS_HELD: AtomicBool = AtomicBool::new(false);

/// The title's streamed pool's use and budget, in bytes.
pub(super) fn title_use() -> (u64, u64) {
    let t = title();
    // SAFETY: the title's counters, eight bytes each in its image; read
    // without its lock, for the log.
    unsafe {
        (
            (t.used as *const u64).read_volatile(),
            (t.budget as *const u64).read_volatile(),
        )
    }
}

/// The allocator's frame line, in every build, beside the line of changes
/// of title memory's mapping (`crate::host`).
pub(crate) fn line(frames: f64) {
    if ARENA[1].load(Relaxed) == 0 {
        return;
    }
    let n: [u64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let c: [f64; COUNTS] = n.map(|n| n as f64 / frames);
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let refused = Refused {
        budget: n[REFUSED_BUDGET],
        budget_bytes: n[REFUSED_BUDGET_BYTES],
        room: n[REFUSED_ROOM],
        room_bytes: n[REFUSED_ROOM_BYTES],
    };
    let said = if must_note(refused, REFUSALS_HELD.load(Relaxed)) {
        let mut r = REFUSALS.lock().unwrap_or_else(|e| e.into_inner());
        let said = r.note(std::time::Instant::now(), refused);
        REFUSALS_HELD.store(r.held(), Relaxed);
        said
    } else {
        None
    };
    if let Some((r, since)) = said {
        let (used, budget) = title_use();
        let from = budget_from(BUDGET_FROM.load(Relaxed));
        tracing::info!("{}", refusals_line(r, since, used, budget, from));
    }
    // The registry walk and allocator lock below are only for the debug
    // line. Do not stop a title present or streaming worker for a hidden line.
    if !tracing::enabled!(tracing::Level::DEBUG) { return; }
    let (counted, resting) = state().as_ref().map_or((0, 0), |s| (s.counted, s.resting.len()));
    let (used, budget) = title_use();
    let (textures, texture_bytes, texture_pages) =
        crate::texevents::placed_in(ARENA[0].load(Relaxed) as u64, ARENA[1].load(Relaxed) as u64);
    tracing::debug!(
        "streamed memory per frame (the layer's allocator): handed out {:.1} CPU blocks, {:.1} GPU blocks, {:.1} CPU \
         slot runs, {:.1} GPU slot runs ({:.1} new small pages); given back {:.1} CPU blocks, {:.1} GPU blocks, \
         {:.1} CPU slot runs, {:.1} GPU slot runs ({:.1} small pages emptied, {:.2} trims, {:.2} blocks made small \
         pages); refused {:.2} for the budget, {:.2} maps undone, {:.2} for room in the arena; blocks given back \
         under a read {:.2} (resting now {}); now in use {:.1} MB by its count, {:.1} MB by the title's \
         (g_mem_stream_pool_used, budget {:.1} MB), arena committed {:.1} MB ({:.1} commits and {:.1} decommits a \
         frame, {:.3} ms in them); {:.1} asks whether a storage read writes a block, {:.3} ms in them; \
         textures placed in it now {} of \
         {:.1} MB, {:.1} MB of that on pages that hold nothing else; loaded textures' pages given up to the system \
         since the start {:.1} MB; broken invariants since the start {}",
        c[BLOCKS_CPU],
        c[BLOCKS_GPU],
        c[SLOTS_CPU],
        c[SLOTS_GPU],
        c[SMALL_PAGES],
        c[FREED_CPU],
        c[FREED_GPU],
        c[FREED_SLOTS_CPU],
        c[FREED_SLOTS_GPU],
        c[SMALL_EMPTIED],
        c[TRIMS],
        c[MADE_SMALL],
        c[REFUSED_BUDGET],
        c[REFUSED_MAPS],
        c[REFUSED_ROOM],
        c[RESTED],
        resting,
        mb(counted),
        mb(used),
        mb(budget),
        mb(COMMITTED.load(Relaxed)),
        c[COMMITS],
        c[DECOMMITS],
        c[SYSTEM_NS] / 1e6,
        c[IN_FLIGHT_ASKS],
        c[IN_FLIGHT_NS] / 1e6,
        textures,
        mb(texture_bytes),
        mb(texture_pages),
        mb(crate::mips::given_up_bytes()),
        BREACHES.load(Relaxed),
    );
}

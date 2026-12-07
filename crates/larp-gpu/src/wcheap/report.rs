#[allow(unused_imports)]
use super::*;

#[cfg(feature = "diagnostics")]
pub(super) mod counts {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::{HOLDERS, LEFTS, NOT_FINALS};

    pub(crate) const LOCKS: usize = 0;
    pub(crate) const UNLOCK_FINAL: usize = 1;
    pub(crate) const UNLOCK_FINAL_BYTES: usize = 2;
    /// By `NotFinal` ([`NOT_FINALS`]).
    pub(crate) const NOT_FINAL: usize = 3;
    pub(crate) const CREATE_FINAL: usize = NOT_FINAL + NOT_FINALS;
    pub(crate) const CREATE_FINAL_BYTES: usize = CREATE_FINAL + 1;
    pub(crate) const CREATE_PLAIN: usize = CREATE_FINAL_BYTES + 1;
    pub(crate) const RELEASES: usize = CREATE_PLAIN + 1;
    /// Refreshes over the heap, and their bytes by class (five: final and
    /// held, final and not held, inside an open lock, ended by a write of
    /// ours, never had an event).
    pub(crate) const REFRESHES: usize = RELEASES + 1;
    pub(crate) const REFRESH_BYTES: usize = REFRESHES + 1;
    /// Refreshes all of whose bytes were final and held; with bytes inside
    /// an open lock; all of whose bytes never had an event.
    pub(crate) const REFRESHES_HELD: usize = REFRESH_BYTES + 5;
    pub(crate) const REFRESHES_OPEN: usize = REFRESHES_HELD + 1;
    pub(crate) const REFRESHES_NEVER: usize = REFRESHES_OPEN + 1;
    /// Taken buffers ([`super::taking`]) by class (unordered-access bind
    /// without initial data, with; copy-destination bind without, with):
    /// count, then bytes.
    pub(crate) const TAKEN: usize = REFRESHES_NEVER + 1;
    pub(crate) const TAKEN_BYTES: usize = TAKEN + 4;
    /// Candidates left to the CPU's side, by `Left` ([`LEFTS`]).
    pub(crate) const LEFT: usize = TAKEN_BYTES + 4;
    /// Takes given back: the creation failed.
    pub(crate) const FAILED: usize = LEFT + LEFTS;
    /// Candidates the layer registered no resource for.
    pub(crate) const UNREGISTERED: usize = FAILED + 1;
    /// Registrations of other buffers over a buffer being taken, let go;
    /// those of them with a host copy made.
    pub(crate) const STALE_ENTRIES: usize = UNREGISTERED + 1;
    pub(crate) const STALE_COPIES: usize = STALE_ENTRIES + 1;
    /// Write locks opened on taken buffers; closed, sending the buffer up
    /// (now, or when its copy is made); closed with no taken buffer
    /// registered (nothing sent).
    pub(crate) const TAKEN_LOCKS: usize = STALE_COPIES + 1;
    pub(crate) const TAKEN_UNLOCKS: usize = TAKEN_LOCKS + 1;
    pub(crate) const TAKEN_UNLOCKS_LOST: usize = TAKEN_UNLOCKS + 1;
    /// Taken buffers released.
    pub(crate) const TAKEN_RELEASED: usize = TAKEN_UNLOCKS_LOST + 1;
    /// The asked bytes of the refreshes (inside an open lock, ended by a
    /// write of ours, never had an event) by the buffer they lie in
    /// (`Holder`, [`HOLDERS`] x 3), and the refreshes with asked bytes in
    /// each.
    pub(crate) const HOLDER_BYTES: usize = TAKEN_RELEASED + 1;
    pub(crate) const HOLDER_REFRESHES: usize = HOLDER_BYTES + 3 * HOLDERS;
    pub(crate) const N: usize = HOLDER_REFRESHES + HOLDERS;

    pub(crate) static FRAME: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

    pub(crate) fn add(what: usize, n: u64) {
        FRAME[what].fetch_add(n, Relaxed);
    }
}

/// The frame lines (diagnostics; `crate::finals::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    use crate::finals::Reader;
    use crate::finals::counts::*;
    use std::sync::atomic::Ordering::Relaxed;
    let c = take(Class::WcHeap);
    let w: [u64; counts::N] = std::array::from_fn(|i| counts::FRAME[i].swap(0, Relaxed));
    let per = |i: usize| c[i] as f64 / frames;
    let mb = |i: usize| c[i] as f64 / 1e6 / frames;
    let wper = |i: usize| w[i] as f64 / frames;
    let wmb = |i: usize| w[i] as f64 / 1e6 / frames;
    let (now, now_bytes) = now(Class::WcHeap);
    let open = open().len();
    tracing::debug!(
        "  write-combined heap: now {} final ranges, {:.1} MB, {} write locks open; per frame \
         made final: by an unlock {:.1} ({:.2} MB), by a creation with initial data {:.1} ({:.2} MB); {:.1} write \
         locks opened; unlocks made nothing final: no lock seen {:.1}, another lock still open {:.1}, not a write \
         lock {:.1}, a texture {:.1}, not a buffer owned in the heap {:.1}; {:.1} creations without initial data, \
         {:.1} releases",
        now,
        now_bytes as f64 / 1e6,
        open,
        wper(counts::UNLOCK_FINAL),
        wmb(counts::UNLOCK_FINAL_BYTES),
        wper(counts::CREATE_FINAL),
        wmb(counts::CREATE_FINAL_BYTES),
        wper(counts::LOCKS),
        wper(counts::NOT_FINAL + NotFinal::NoLock as usize),
        wper(counts::NOT_FINAL + NotFinal::StillOpen as usize),
        wper(counts::NOT_FINAL + NotFinal::NotWrite as usize),
        wper(counts::NOT_FINAL + NotFinal::Texture as usize),
        wper(counts::NOT_FINAL + NotFinal::NotOwned as usize),
        wper(counts::CREATE_PLAIN),
        wper(counts::RELEASES),
    );
    tracing::debug!(
        "  write-combined heap per frame, final ranges ended by: an event over them {:.1}, a write lock opened {:.1}, \
         the buffer's release {:.1}, a fresh allocation over them {:.2} (expected 0), a copy-back of shader writes \
         {:.2}, another write of ours {:.2}; {:.2} remaps of the runtime's over final ranges (nothing ended); since \
         the start {} ranges ended by copy-backs (final ranges the GPU wrote)",
        per(ENDED + Ended::Replaced as usize),
        per(ENDED + Ended::LockOpened as usize),
        per(ENDED + Ended::BufferReleased as usize),
        per(ENDED + Ended::Allocated as usize),
        per(ENDED + Ended::CopiedBack as usize),
        per(ENDED + Ended::Written as usize),
        per(REMAPS),
        ever(Class::WcHeap, EVER_COPIED_BACK),
    );
    tracing::debug!(
        "  write-combined heap per frame, refreshes of host copies over it: {:.0}, their bytes (where no shader \
         writes) by class: final and held, passed over {:.2} MB; final, copied once {:.2} MB; inside an open lock \
         {:.2} MB; ended by a write of ours since their event {:.2} MB; never had an event {:.2} MB; refreshes all \
         final and held {:.0}, with bytes inside an open lock {:.0}, all never had an event {:.0}; not asked and not \
         copied because final: buffer refreshes {:.0} pieces {:.2} MB ({:.0} refreshes with nothing else to do), root \
         views by size {:.0} pieces {:.2} MB; copied once: buffer refreshes {:.0} ({:.2} MB), root views by size {:.0} \
         ({:.2} MB); read from title memory inside final ranges: buffer refreshes and root views by size {:.2} MB, once per generation {:.2} MB, by \
         the check {:.2} MB",
        wper(counts::REFRESHES),
        wmb(counts::REFRESH_BYTES),
        wmb(counts::REFRESH_BYTES + 1),
        wmb(counts::REFRESH_BYTES + 2),
        wmb(counts::REFRESH_BYTES + 3),
        wmb(counts::REFRESH_BYTES + 4),
        wper(counts::REFRESHES_HELD),
        wper(counts::REFRESHES_OPEN),
        wper(counts::REFRESHES_NEVER),
        per(SKIPS),
        mb(SKIP_BYTES),
        per(SKIPPED_WHOLE),
        per(SKIPS + 1),
        mb(SKIP_BYTES + 1),
        per(UPLOADS),
        mb(UPLOAD_BYTES),
        per(UPLOADS + 1),
        mb(UPLOAD_BYTES + 1),
        mb(READ_INSIDE + Reader::Refresh as usize) + mb(READ_INSIDE + Reader::BySize as usize),
        mb(READ_INSIDE + Reader::Once as usize),
        mb(READ_INSIDE + Reader::Check as usize),
    );
    let holder = |h: Holder| {
        let at = counts::HOLDER_BYTES + 3 * h as usize;
        format!(
            "{:.0} refreshes, {:.2} / {:.2} / {:.2} MB",
            wper(counts::HOLDER_REFRESHES + h as usize),
            wmb(at),
            wmb(at + 1),
            wmb(at + 2)
        )
    };
    tracing::debug!(
        "  write-combined heap per frame, the bytes those refreshes asked about (inside an open lock / ended by a write \
         of ours since their event / never had an event) by what they lie in: ring members with a GPU-write bind left \
         to title memory {}; other ring members {}; buffers that are no ring member {}; no buffer the creation hook saw \
         {}",
        holder(Holder::GpuWriteRing),
        holder(Holder::Ring),
        holder(Holder::Buffer),
        holder(Holder::Nothing),
    );
    if crate::finals::check::on(Class::WcHeap) {
        tracing::debug!(
            "  write-combined heap checked (LARP_WCHEAP_FINAL_CHECK) per frame: {:.0} ranges checksummed again \
             ({:.1} MB read for checksums in all); since the start {} ranges whose title bytes changed while final \
             with no lock open (expected 0), {} whose bytes could not be read at their first copy (not checked)",
            per(CHECKS),
            mb(CHECK_BYTES),
            ever(Class::WcHeap, EVER_CHANGED),
            ever(Class::WcHeap, EVER_UNREADABLE),
        );
    }
    report_taken(frames, &w);
    crate::bufobj::report(frames);
}

/// The lines of the buffers the GPU writes.
#[cfg(feature = "diagnostics")]
pub(super) fn report_taken(frames: f64, w: &[u64; counts::N]) {
    use counts::*;
    let wper = |i: usize| w[i] as f64 / frames;
    let wmb = |i: usize| w[i] as f64 / 1e6 / frames;
    let taken: u64 = (0..4).map(|i| w[TAKEN + i]).sum();
    let taken_bytes: u64 = (0..4).map(|i| w[TAKEN_BYTES + i]).sum();
    // The uploads since the start; per frame against the last report.
    static LAST: Mutex<[u64; 5]> = Mutex::new([0; 5]);
    let ups: [u64; 5] = std::array::from_fn(|i| crate::shadow::OWNED_UPLOADS[i].load(Relaxed));
    let up = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d: [u64; 5] = std::array::from_fn(|i| ups[i] - last[i]);
        *last = ups;
        d
    };
    let [copies, copy_bytes] = crate::shadow::taken_copies();
    let [ranges, range_bytes] = crate::regions::taken_now();
    tracing::debug!(
        "  write-combined heap, buffers the GPU writes per frame: taken {:.1} ({:.2} MB): \
         unordered-access bind without initial data {:.1} ({:.2} MB), with {:.1} ({:.2} MB), copy-destination bind \
         without {:.1} ({:.2} MB), with {:.1} ({:.2} MB); left to title memory: ring members {:.1}, readback rings \
         {:.1}, over a range the GPU owns already {:.1}; takes given back (creation \
         failed) {:.1}; candidates with no resource registered {:.1}; found at the take: other buffers' registrations \
         over it {:.1}, with a host copy made {:.1}; uploads from title memory to the copies: first (initial data, or \
         a write before the copy) {:.1} ({:.2} MB), at a write lock's close {:.1} ({:.2} MB), with no upload buffer \
         {:.1}; write locks on taken buffers opened {:.1}, closed {:.1}, closed with no buffer registered {:.1}; \
         released {:.1}; read locks on taken buffers since the start {} (expected 0); creations over a taken buffer whose release was \
         not seen since the start {} (expected 0); now {} taken ranges ({:.1} MB), \
         {} copies holding {:.1} MB of the card's memory (the first uploads, the taken ranges and the copies include \
         the readback objects of both heaps); ring members of the rings whose members are taken (the \
         shallow-water rings, the ray-tracing instance rings, ring 14AB1A5A8+0x10, the per-view record writer's ring, ring 1498FB580) \
         taken since the start {} ({:.2} MB), now {} live",
        taken as f64 / frames,
        taken_bytes as f64 / 1e6 / frames,
        wper(TAKEN),
        wmb(TAKEN_BYTES),
        wper(TAKEN + 1),
        wmb(TAKEN_BYTES + 1),
        wper(TAKEN + 2),
        wmb(TAKEN_BYTES + 2),
        wper(TAKEN + 3),
        wmb(TAKEN_BYTES + 3),
        wper(LEFT + Left::Ring as usize),
        wper(LEFT + Left::Readback as usize),
        wper(LEFT + Left::Overlap as usize),
        wper(FAILED),
        wper(UNREGISTERED),
        wper(STALE_ENTRIES),
        wper(STALE_COPIES),
        up[0] as f64 / frames,
        up[1] as f64 / 1e6 / frames,
        up[2] as f64 / frames,
        up[3] as f64 / 1e6 / frames,
        up[4] as f64 / frames,
        wper(TAKEN_LOCKS),
        wper(TAKEN_UNLOCKS),
        wper(TAKEN_UNLOCKS_LOST),
        wper(TAKEN_RELEASED),
        READ_LOCKS_TAKEN.load(Relaxed),
        STALE_TAKES.load(Relaxed),
        ranges,
        range_bytes as f64 / 1e6,
        copies,
        copy_bytes as f64 / 1e6,
        TAKEN_RINGS.load(Relaxed),
        TAKEN_RING_BYTES.load(Relaxed) as f64 / 1e6,
        registry().values().filter(|b| b.taken && b.ring).count(),
    );
    check::report(frames);
    // The live taken buffers sent up most at write locks' close.
    let mut top: Vec<(usize, usize, u16, u64, String)> = registry()
        .iter()
        .filter(|(_, b)| b.taken && b.lock_uploads > 0)
        .map(|(&m, b)| (m, b.len, b.bind, b.lock_uploads, crate::writers::chain_text(&b.chain)))
        .collect();
    if !top.is_empty() {
        top.sort_by(|a, b| b.3.cmp(&a.3));
        let total = top.len();
        top.truncate(10);
        let rows: Vec<String> = top
            .iter()
            .map(|(m, len, bind, n, chain)| format!("{m:#x} {len} bytes bind {bind:#x}: {n}, created by {chain}"))
            .collect();
        tracing::debug!(
            "  write-combined heap, taken buffers now live sent up whole at write locks' close since their creation \
             ({total} buffers; the 10 most): {}",
            rows.join("; ")
        );
    }
}

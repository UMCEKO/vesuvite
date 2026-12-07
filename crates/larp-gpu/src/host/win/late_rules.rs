#[allow(unused_imports)]
use super::*;

/// Whether a queue's submissions go to the card without a wait for each:
/// always but in the timing run (`LARP_GPU_TIMING`, which waits for
/// every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in one run a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// So a queue's submission is sent and joins a line of "flights"
/// ([`Flight`]); the thread goes on to the next one while the card runs.
/// A thread of its own ([`relay_worker`]) lands flights as soon as the
/// card has run them, in the order they were sent and without the
/// submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. Where the title, or our own preparing, can observe what
/// the flights do, [`Host::settle`] waits until that thread has landed
/// what is in the air. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a read-back or
///    map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]); a read that runs no code of ours waits only
///    until the flights that declared that memory have landed, not for
///    everything in the air (the walls of the first room were found drawn
///    in every run with this and in fewer than half without it);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, the title wrote a page of it since it was last
///    copied, and the bytes the title changed cannot be put in beside the
///    flights' writes ([`stale_under_flights`], below);
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the flights hold [`LATE_MOST`] host lists: it waits until there are
///    fewer, not until there are none.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind the fence signal right after the list that ends at the
/// write (the flight's own signal for a write no wait had named when it
/// was recorded), which is the order the wait asks for.
///
/// With every settle done on the thread that holds the submission lock
/// (wait for everything in the air, copy back with the card standing, only
/// then go on preparing) the frame stayed a relay: the card worked about
/// 242 ms of it and one thread prepared, waited and copied back for about
/// 220. What makes landing on another thread safe is in
/// `crate::shadow`'s notes on the relay (ranges counted per flight; a merge that never
/// stores into memory the card may be writing; sends to card copies
/// numbered) and here: flights land in the order of [`LINE`] by one
/// thread, so a later flight's results never reach title memory before an
/// earlier flight's; the compare on the card stores the hash it made, so
/// each flight's compare flags exactly what changed since the compare
/// before it, however late the pieces are fetched; the fetch goes to the
/// queue under [`QUEUE_ORDER`], which says which sends of title bytes the
/// card had received when it ran.
///
/// Where the title wrote a page that lies in a range a flight's shaders
/// may write, the bytes the title changed are found (the page as it is now
/// against what the copy held when the flight was prepared) and put into
/// the copy, and only those: what the flight's shaders write beside them
/// stays (`Shadow::merge_under_writes`). The flights are settled for it
/// only where that cannot be done: memory that is not write-watched, or a
/// copy in the card's memory with more changed runs than a submission
/// should send up one by one. Settling there instead settled the flights
/// five times a frame of twelve in one run, each time with the card's work
/// still to wait for: 172 ms a frame of waiting were left of 200. What
/// differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
///
/// The present is no point where flights are settled either. The copy to
/// the back buffer is sent as a flight of its own (`Host::execute_own`, a
/// list of its own for each present in the air) and the swap chain is told
/// to present behind it; the queue's call returns, and the card finishes
/// the frame while the title records the next one. What is left out with
/// it: the look whether the presented frame is black (diagnostics; it
/// reads the frame back at once). A frame that is saved or listed is
/// presented the old way. Once every second and a half a submission
/// settles the flights all the same, for the sweep that lets idle host
/// objects go (it needs nothing in the air).
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_GPU_TIMING").is_none())
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`late`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
pub(super) static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`late`]): who waits for that looks
/// again, and the lander ([`lander`]) takes their lists.
pub(super) static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`late`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
pub(super) static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// The relay's last fetch of card copies' pieces on the graphics queue
/// ([`Host::relay_card_back`]): its fence, the value signalled behind it,
/// and the value the compute queue was last told to wait for
/// ([`Host::behind_fetch`]). Set and read with [`QUEUE_ORDER`] held.
pub(super) struct FetchMark {
    pub(super) fence: ID3D12Fence,
    pub(super) value: u64,
    pub(super) told: u64,
}
// SAFETY: a D3D12 fence (free-threaded).
unsafe impl Send for FetchMark {}
pub(super) static RELAY_FETCH: Mutex<Option<FetchMark>> = Mutex::new(None);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`late`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
pub(super) static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Since the last frame-rate line, with [`inflight_fetch`]: pieces merged
/// from the slots their flights fetched them to, their bytes, landings that
/// went the old way because a plan's pieces overflowed the slots, and
/// landings that fetched the old way (for any reason, overflow too).
pub(super) static INFLIGHT_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// After a fetch the old way taken with the queue's count at `after`, for
/// plans whose highest send is `landed`: up to which send the notes of
/// sends to card copies may go (`crate::shadow::relay_fetched`).
///
/// Without [`inflight_fetch`] every later merge is of a later fetch, whose
/// count is `after` or more: notes up to `after` are of no use, as before.
/// With it, a flight still in the air, sent before the fetch, merges its
/// own slot with "fetched after" its own send, which may be below `after`:
/// it needs the notes of the sends between, or it takes the title's bytes
/// that went up in them for its shaders' writes and puts its older card
/// bytes over them. (Flights 5, 6, 7 in the air; 5 lands the old way with
/// the count at 7; a title byte went up in send 7 into a piece 6's shaders
/// write; 6 lands from its slot, which holds that byte from before send 7.)
/// So the mark goes only to the landed plans' highest send: every flight
/// still to land was sent after it, and every later fetch the old way
/// takes a count at least that high. (`CardInflight::brought` is another
/// matter: the card's bytes the fetch put in the CPU's side, not the
/// title's.)
pub(crate) fn fallback_fetched_mark(inflight: bool, after: u64, landed: Option<u64>) -> u64 {
    match (inflight, landed) {
        (false, _) => after,
        (true, Some(landed)) => landed.min(after),
        (true, None) => 0,
    }
}

/// The landed mark of [`CARD_FETCH`]'s tickets after ticket `k` landed: one
/// past `k` if that is ahead of `landed`, in wrapping order (tickets in the
/// air are always within 2^31 of the mark), else `landed`.
pub(crate) fn inflight_raise(landed: u32, k: u32) -> u32 {
    let next = k.wrapping_add(1);
    if (next.wrapping_sub(landed) as i32) > 0 { next } else { landed }
}

/// With [`inflight_fetch`], after a landing merged (either way): the tickets
/// these plans' fetches took are landed, and their slots may be written
/// over. Plans land in the line's order and tickets are taken in the
/// order the compares run (a UAV barrier opens every compare's list, and
/// two compares on different host queues are ordered by a wait, [`meet`]),
/// which is the line's, so every ticket of a plan in the air is ahead of
/// these.
///
/// The counter is never reset and wraps after 2^32 tickets: the mark is
/// raised in wrapping order ([`inflight_raise`]), and the slots are a power
/// of two, so `k % slots` runs on across the wrap. shortcut: ticket
/// 0xffff_ffff reads as [`INFLIGHT_NONE`]; a flagged piece that draws it
/// copies nothing and its landing goes the old way, once every 2^32.
pub(super) fn inflight_tickets_landed(plans: &[&CardPlan]) {
    let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(work) = work.as_mut() else {
        return;
    };
    let dwords = (work.differs.2 / 4) as usize;
    let Some(inflight) = work.inflight.as_mut() else {
        return;
    };
    // SAFETY: the mapping of the tickets; these plans' fetches have run.
    let table = unsafe { std::slice::from_raw_parts((inflight.table.1 as *const u32).add(1), dwords) };
    for plan in plans.iter().filter(|p| p.inflight) {
        for r in plan.ranges.iter().filter(|r| r.compared) {
            for p in 0..r.span.pieces {
                if let Some(&k) = table.get((r.at + p) as usize)
                    && k != INFLIGHT_NONE
                {
                    inflight.landed = inflight_raise(inflight.landed, k);
                }
            }
        }
    }
    // Every flight still to land was sent after these: what fetches the old
    // way brought up to them concerns none of them.
    if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
        inflight.brought.retain(|b| b.3 > last);
    }
}

/// Of the line's things in order (a flight: its host queue and the value
/// signalled on that queue's fence behind it; a write or a signal behind a
/// flight: `None`): how many, from the front, can be landed when the card
/// has reached `completed` on each queue's fence: everything ahead of the
/// first flight it has not run. A later flight never lands before an
/// earlier one, whichever queue each ran on, and what follows a flight (its
/// bottom-of-pipe writes, signals) never before the flight.
pub(super) fn landable(line: &[Option<(usize, u64)>], completed: [u64; 2]) -> usize {
    line.iter().position(|f| f.is_some_and(|(q, f)| f > completed[q])).unwrap_or(line.len())
}

/// For one plan of copies in the card's memory, with [`late`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range: all of them
/// flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
pub(super) fn flagged_pieces(flags: &[(usize, u32, bool)]) -> std::collections::HashSet<(usize, u32)> {
    flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect()
}

/// The most host lists in the air before the submitting thread waits for
/// fewer (128 stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, in three runs;
/// 32 settled the flights three times a
/// frame in one run and 64 still 1.3-1.7 times in another, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before.
pub(super) const LATE_MOST: usize = 256;

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
pub(super) type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// Per host copy, ranges (address, end) a submission's card copies wrote
/// from another host copy ([`refresh_late`]), and that copy: kept closed
/// to the copy's refreshes until the submission lands, with nothing put
/// back into title memory from them (the other copy's own flight puts the
/// same bytes there). Until then they count as that other copy's writes
/// in the air.
pub(super) type Closed = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>, std::sync::Arc<crate::shadow::Shadow>);

/// What flights' [`Closed`] ranges add to the line: (address, end) and
/// (owner, address, end), the owner the copy the bytes came from.
pub(super) fn closed_in_line(closed: &[Closed]) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    closed
        .iter()
        .flat_map(|(_, ranges, from)| ranges.iter().map(move |&(a, b)| (std::sync::Arc::as_ptr(from) as usize, a, b)))
}

/// Adds ranges not already present, retaining a borrowed slice when no
/// new range is needed. The callback receives each duplicate in input order.
pub(super) fn merge_release_ranges(
    into: &mut std::borrow::Cow<'_, [(usize, usize)]>,
    ranges: &[(usize, usize)],
    mut duplicate: impl FnMut((usize, usize)),
) {
    for &range in ranges {
        if into.contains(&range) {
            duplicate(range);
        } else {
            into.to_mut().push(range);
        }
    }
}

#[cfg(test)]
pub(super) mod release_range_tests {
    use super::merge_release_ranges;
    use std::borrow::Cow;

    #[test]
    fn duplicate_ranges_keep_the_borrowed_slice() {
        let back = [(4, 8), (12, 16)];
        let closed = [(4, 8), (12, 16)];
        let mut merged = Cow::Borrowed(&back[..]);
        let mut duplicates = Vec::new();

        merge_release_ranges(&mut merged, &closed, |range| duplicates.push(range));

        assert!(matches!(merged, Cow::Borrowed(_)));
        assert_eq!(&*merged, &back);
        assert_eq!(duplicates, closed);
    }

    #[test]
    fn new_ranges_clone_only_when_the_merge_is_needed() {
        let back = [(4, 8), (12, 16)];
        let closed = [(4, 8), (20, 24)];
        let mut merged = Cow::Borrowed(&back[..]);
        let mut duplicates = Vec::new();

        merge_release_ranges(&mut merged, &closed, |range| duplicates.push(range));

        assert!(matches!(merged, Cow::Owned(_)));
        assert_eq!(&*merged, &[(4, 8), (12, 16), (20, 24)]);
        assert_eq!(duplicates, [(4, 8)]);
    }
}

#[cfg(test)]
pub(super) mod nvidia_blackwell_tests {
    use super::is_nvidia_blackwell_description;

    #[test]
    fn is_nvidia_blackwell_description_distinguishes_blackwell_from_ada_and_ampere() {
        for blackwell in [
            "NVIDIA GeForce RTX 5060 Laptop GPU",
            "NVIDIA GeForce RTX 5070 Ti",
            "NVIDIA GeForce RTX 5080",
            "NVIDIA GeForce RTX 5090",
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        ] {
            assert!(is_nvidia_blackwell_description(blackwell), "{blackwell}");
        }
        for other in [
            "NVIDIA GeForce RTX 4070 Ti SUPER",
            "NVIDIA GeForce RTX 4060 Ti",
            "NVIDIA GeForce RTX 3070 Ti",
            "Quadro RTX 5000",
            "NVIDIA RTX 5000 Ada Generation",
        ] {
            assert!(!is_nvidia_blackwell_description(other), "{other}");
        }
    }
}

/// A landed flight's declared ranges released: each declared range of a
/// copy once ([`crate::shadow::Shadow::copy_back_done`]), whether its
/// shaders write it (`back`), its card copies do ([`Closed`]), or both.
///
/// Each submission that declares a range counts once in the copy's
/// flights' counts, however it declares it (`writing` or `closing`, any
/// number of times). The landing released `back` and then each `Closed`
/// group: a range in both (a title buffer copy done on the card,
/// [`copy_late`], whose destination is also a piece of a refresh done on
/// the card, [`refresh_late`]) or in two groups was released twice, and
/// with another flight in the air holding it too, that flight's hold went
/// with it: the range open to refreshes (title bytes over what its
/// shaders write), its bytes taken again for a later snapshot, and with
/// nothing else declared the snapshot given back while that flight was
/// still to be compared with it.
///
/// The pages a flight's card copies wrote from another copy ([`Closed`])
/// keep that copy's bytes, and stay noted current, until the title writes
/// them: where the other copy's bytes were not the title's (bytes of it
/// the write watch did not flag, a merge left with title memory not
/// there), nothing takes the title's again.
///
/// With diagnostics, each range that is no longer held though a flight
/// still in the air declared it is said (`crate::shadow::RACE` 0), and
/// ranges that were released twice are counted (1) either way.
pub(super) fn release(flight: &Flight) {
    // Borrow ranges in the common case; allocate only when ranges from
    // back and closed need to be merged for the same shadow.
    let mut all: Vec<(
        &std::sync::Arc<crate::shadow::Shadow>,
        std::borrow::Cow<'_, [(usize, usize)]>,
    )> = flight
        .back
        .iter()
        .map(|(shadow, ranges)| {
            (shadow, std::borrow::Cow::Borrowed(ranges.as_slice()))
        })
        .collect();
    for (shadow, ranges, _) in &flight.closed {
        match all.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
            Some((_, list)) => {
                let number = flight.number;
                merge_release_ranges(list, ranges, |range| {
                    crate::shadow::race(1, || {
                        format!("flight {number}: {range:x?} both written and closed, or closed twice")
                    });
                });
            }
            None => all.push((shadow, std::borrow::Cow::Borrowed(ranges.as_slice()))),
        }
    }
    for (shadow, ranges) in &all {
        shadow.copy_back_done(ranges);
    }
    #[cfg(feature = "diagnostics")]
    {
        let open: Vec<(&std::sync::Arc<crate::shadow::Shadow>, (usize, usize))> = all
            .iter()
            .flat_map(|(shadow, ranges)| ranges.iter().map(move |&range| (*shadow, range)))
            .filter(|(shadow, range)| !shadow.holds(*range))
            .collect();
        if open.is_empty() {
            return;
        }
        let line = line();
        for (shadow, range) in open {
            let held = line.line.iter().find_map(|item| match item {
                Late::Run(f)
                    if f.back.iter().any(|(s, r)| std::sync::Arc::ptr_eq(s, shadow) && r.contains(&range))
                        || f.closed.iter().any(|(s, r, _)| std::sync::Arc::ptr_eq(s, shadow) && r.contains(&range)) =>
                {
                    Some(f.number)
                }
                _ => None,
            });
            if let Some(later) = held {
                let number = flight.number;
                crate::shadow::race(0, || format!("flight {number} released {range:x?}, which flight {later} in the air declared"));
            }
        }
    }
}

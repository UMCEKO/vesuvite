#[allow(unused_imports)]
use super::*;

/// What still went through title memory where the GPU
/// owns it, by kind ([`REFUSED_WORDS`]): left undone, or done as before
/// where nothing else can be. Counted in every build, said once each.
pub(crate) static REFUSED: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

pub(super) const REFUSED_WORDS: [&str; 9] = [
    "rectangle lists whose vertices lie in it not drawn",
    "read backs into it not made (a pitch or offset the host cannot copy to)",
    "bottom-of-pipe writes into it made in title memory only",
    "constants in it read from title memory (no room on the card for the list)",
    "title copies over it not made (no host copy)",
    "windows of title memory outside buffers made in it",
    "windows of title memory made partly over a taken buffer (mirrored: their bytes there are title memory's)",
    "windows of title memory already over a buffer when it was taken (mirrored as before)",
    "title copies partly over it made in title memory (a side neither wholly the GPU's nor wholly not)",
];

/// Kinds of [`REFUSED`].
#[derive(Clone, Copy)]
pub(crate) enum Refused {
    Rects,
    ReadBack,
    Write,
    Constants,
    Copy,
    Window,
    /// A window outside buffers made partly over a taken buffer.
    WindowPart,
    /// A window outside buffers that lay over a buffer when it was taken.
    WindowBefore,
    /// A title copy with a side partly in memory the GPU owns.
    CopyPart,
}

/// Something of kind `kind` at `[at, at + len)` went through title memory
/// that the GPU owns ([`REFUSED`]); said once per kind.
pub(crate) fn refused(kind: Refused, at: usize, len: usize) {
    if REFUSED[kind as usize].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            len,
            "memory the GPU owns: {} (said once; diagnostics builds count them with the reservations)",
            REFUSED_WORDS[kind as usize]
        );
    }
}

/// A window of title memory outside buffers, `[start, start + bytes)` for
/// an ask of `[at, at + len)` made at `asker`, lies partly over a taken
/// buffer: it is mirrored as any window, so on the card it shows title
/// memory's bytes there and not what the GPU wrote into the buffer.
/// Counted with [`REFUSED`]. Harmless while no ask reads those bytes (an
/// ask inside the buffer gets the buffer's copy, and a view through the
/// window reads only its own range), so said only at the debug level; an
/// ask that reads them is [`ask_reaches_taken`].
#[cold]
pub(crate) fn window_over_taken(at: usize, len: usize, start: usize, bytes: usize, asker: &'static std::panic::Location<'static>) {
    let nth = REFUSED[Refused::WindowPart as usize].fetch_add(1, Relaxed) + 1;
    tracing::debug!(
        at = format_args!("{at:#x}"),
        len,
        window = format_args!("{start:#x}+{bytes:#x}"),
        asker = %asker,
        nth,
        "memory the GPU owns: a window of title memory outside buffers is made partly over a buffer the GPU \
         owns (harmless unless an ask through it reads there)"
    );
}

/// Asks through windows of title memory that read part of a taken buffer,
/// since the start.
pub(crate) static WINDOW_READS_TAKEN: AtomicU64 = AtomicU64::new(0);

/// An ask of `[at, at + len)` made at `asker`, through the window
/// `[start, start + bytes)` of title memory outside buffers, reads part of
/// a taken buffer: on the card it gets title memory's bytes there, not
/// what the GPU wrote into the buffer. Counted, and said as an error, the
/// first [`SAID_EACH`] one by one with the buffers met and the frame.
#[cold]
pub(crate) fn ask_reaches_taken(at: usize, len: usize, start: usize, bytes: usize, asker: &'static std::panic::Location<'static>) {
    let nth = WINDOW_READS_TAKEN.fetch_add(1, Relaxed) + 1;
    if nth <= SAID_EACH || nth.is_power_of_two() {
        tracing::error!(
            at = format_args!("{at:#x}"),
            len,
            window = format_args!("{start:#x}+{bytes:#x}"),
            asker = %asker,
            nth,
            frame = crate::frame::current(),
            buffers = %taken_met(at, len),
            "memory the GPU owns: an ask through a window of title memory outside buffers reads part of a \
             buffer the GPU owns: it gets title memory's bytes there, not what the GPU holds (the first 16 \
             said, then each that doubles the count)"
        );
    }
}

/// Reads of title memory inside taken buffers by the layer
/// (`crate::host::copy_mapped`, `read_into`): bytes the GPU no longer keeps
/// there, read all the same by a reader with no path to the card. Since the
/// start: reads, bytes; and per frame (taken by the frame lines).
pub(crate) static STALE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`STALE`] by where in the layer the read was made.
pub(super) static STALE_AT: std::sync::Mutex<Vec<(&'static std::panic::Location<'static>, u64, u64)>> =
    std::sync::Mutex::new(Vec::new());

/// A read of title memory `[at, at + len)` made at `from` met a taken
/// buffer ([`touches_taken`]): counted, and said as an error, a reader's
/// first [`SAID_EACH`] one by one with the buffers met and the frame: what
/// was read is not what the GPU holds, and whatever is made of it (a
/// buffer's copy on the card, a compare) is wrong from there on. (Said
/// once per reader as a warning, it stood unread at the second of the
/// upscaler's level change in three runs.)
#[cold]
pub(crate) fn stale_read(at: usize, len: usize, from: &'static std::panic::Location<'static>) {
    STALE[0].fetch_add(1, Relaxed);
    STALE[1].fetch_add(len as u64, Relaxed);
    STALE[2].fetch_add(1, Relaxed);
    STALE[3].fetch_add(len as u64, Relaxed);
    let nth = {
        let mut by = STALE_AT.lock().unwrap_or_else(|e| e.into_inner());
        match by.iter_mut().find(|e| std::ptr::eq(e.0, from)) {
            Some(e) => {
                e.1 += 1;
                e.2 += len as u64;
                e.1
            }
            None => {
                by.push((from, 1, len as u64));
                1
            }
        }
    };
    if nth <= SAID_EACH || nth.is_power_of_two() {
        tracing::error!(
            at = format_args!("{at:#x}"),
            len,
            reader = %from,
            nth,
            frame = crate::frame::current(),
            buffers = %taken_met(at, len),
            "title memory read inside a buffer the GPU owns: the bytes there are not what the GPU holds \
             (a reader's first 16 said, then each that doubles its count)"
        );
    }
}

/// The stale reads by reader since the start, most bytes first.
pub(crate) fn stale_readers() -> Vec<(String, u64, u64)> {
    let by = STALE_AT.lock().unwrap_or_else(|e| e.into_inner());
    let mut out: Vec<(String, u64, u64)> = by.iter().map(|e| (e.0.to_string(), e.1, e.2)).collect();
    out.sort_by(|a, b| b.2.cmp(&a.2));
    out
}

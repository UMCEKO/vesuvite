#[allow(unused_imports)]
use super::*;

/// Differing bytes less than this far apart are one run.
#[cfg(feature = "diagnostics")]
pub(super) const RUN_GAP: usize = 16;
/// The runs of a differing range said and followed, at most: its first.
#[cfg(feature = "diagnostics")]
pub(super) const RUNS: usize = 8;
/// The bytes of title memory kept from a run's start at the submission,
/// against which an announcement's are held ([`Stated::same`]).
#[cfg(feature = "diagnostics")]
pub(super) const SAMPLE: usize = 16;
/// The flips after a submission over which its differing ranges are
/// followed: as many as a frame heap has buffers at most, so a range of a
/// frame heap is not followed into its buffer's next frame.
#[cfg(feature = "diagnostics")]
pub(super) const FOLLOW_FLIPS: u64 = 3;
/// The differing ranges followed at once, at most; more are counted.
#[cfg(feature = "diagnostics")]
pub(super) const FOLLOW_MOST: usize = 4096;

/// An announcement ([`written`]) that covered the first byte of a run of
/// differing bytes after the list's submission.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
pub(super) struct Stated {
    pub(super) event: Event,
    /// Whether the list's flight had landed (`crate::host::finished`).
    pub(super) landed: bool,
    /// Flips between the submission and the announcement.
    pub(super) flips: u64,
    /// Whether the announcement carried, from the run's start, the bytes
    /// title memory held at the submission: the bytes the list was sent
    /// beside are the ones the title stated final then.
    pub(super) same: bool,
}

/// A run of differing bytes of a followed range: title memory `[from, to)`,
/// the first [`SAMPLE`] bytes from `from` at the submission (`n` of them),
/// and the first announcement that covered `from`.
#[cfg(feature = "diagnostics")]
pub(super) struct Run {
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) now: [u8; SAMPLE],
    pub(super) n: u8,
    pub(super) stated: Option<Stated>,
}

/// A differing range of a list's reads, followed from the list's
/// submission until each of its runs is stated or [`FOLLOW_FLIPS`] flips
/// have passed.
#[cfg(feature = "diagnostics")]
pub(super) struct Followed {
    /// Its number in the lines.
    pub(super) id: u64,
    /// Whether the range was said in full: its outcome is said too.
    pub(super) said: bool,
    /// Title memory `[at, at + len)`, in the heap's part `part`.
    pub(super) at: usize,
    pub(super) len: usize,
    pub(super) part: &'static str,
    pub(super) asker: Asker,
    pub(super) sent: Sent,
    /// [`FLIPS`] at the submission.
    pub(super) flip: u64,
    pub(super) runs: Vec<Run>,
    /// The range's runs beyond those followed.
    pub(super) more: u32,
}

#[cfg(feature = "diagnostics")]
impl Followed {
    /// The line said when a range said in full is settled.
    pub(super) fn line(&self) -> String {
        let stated = self.runs.iter().filter(|r| r.stated.is_some()).count();
        let runs: Vec<String> = self
            .runs
            .iter()
            .map(|r| {
                let place = format!("+{:#x} ({} bytes)", r.from - self.at, r.to - r.from);
                match r.stated {
                    None => format!("{place}: not stated"),
                    Some(s) => format!(
                        "{place}: {} {} {} flips after the submission, {} bytes",
                        s.event.words(),
                        if s.landed { "after its flight landed," } else { "before its flight landed," },
                        s.flips,
                        if s.same { "the same" } else { "other" },
                    ),
                }
            })
            .collect();
        format!(
            "the fed graphics heap's range {} ({:#x} bytes at {:#x} in {}, read by a {} of {}, submission {}) followed to the \
             title's statements: {stated} of its first {} runs of differing bytes (of {}) stated by the flip {FOLLOW_FLIPS} \
             after the submission: {}",
            self.id,
            self.len,
            self.at,
            self.part,
            self.asker.0,
            program_words(self.asker.1),
            self.sent.number,
            self.runs.len(),
            self.runs.len() + self.more as usize,
            runs.join(", "),
        )
    }
}

/// The outcome of a settled range, by its first run: stated before the
/// list's flight landed (the same bytes, other bytes), after it landed and
/// before the next flip (same, other), by flip [`FOLLOW_FLIPS`] (same,
/// other), or not by then.
#[cfg(feature = "diagnostics")]
pub(super) const OUTCOMES: usize = 7;

#[cfg(feature = "diagnostics")]
pub(super) fn outcome(stated: Option<Stated>) -> usize {
    match stated {
        Some(s) if !s.landed => usize::from(!s.same),
        Some(s) if s.flips == 0 => 2 + usize::from(!s.same),
        Some(s) => 4 + usize::from(!s.same),
        None => 6,
    }
}

/// The ranges settled since the last report, by the heap's part, whether
/// the list was submitted after a flip that followed its recording, and
/// whether it was a released part ([`outcome`]); and the differing ranges
/// not followed ([`FOLLOW_MOST`]).
#[cfg(feature = "diagnostics")]
pub(super) type OutcomeKey = (&'static str, bool, bool);
#[cfg(feature = "diagnostics")]
pub(super) static SETTLED: Mutex<Vec<(OutcomeKey, [u64; OUTCOMES])>> = Mutex::new(Vec::new());
#[cfg(feature = "diagnostics")]
pub(super) static UNFOLLOWED: AtomicU64 = AtomicU64::new(0);

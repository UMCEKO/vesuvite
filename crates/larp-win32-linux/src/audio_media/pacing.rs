use std::sync::OnceLock;
use std::time::{Duration, Instant};

const DEFAULT_CUSHION_MS: u64 = 25;
const MIN_CUSHION_MS: u64 = 10;
const MAX_CUSHION_MS: u64 = 200;

pub(super) fn cushion_ms() -> u64 {
    static CUSHION: OnceLock<u64> = OnceLock::new();
    *CUSHION.get_or_init(|| {
        std::env::var("LARP_AUDIO_CUSHION_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_CUSHION_MS)
            .clamp(MIN_CUSHION_MS, MAX_CUSHION_MS)
    })
}

pub(super) fn cushion_frames(sample_rate: u32) -> u64 {
    cushion_ms() * u64::from(sample_rate) / 1000
}

pub(super) struct DeadlineTick {
    pub due: u32,
    pub next_deadline: Instant,
}

/// Counts the periods elapsed since `deadline`, never more than `max_due`; falling further behind resets the phase to `now + period` instead of bursting.
pub(super) fn advance_deadline(
    deadline: Instant,
    now: Instant,
    period: Duration,
    max_due: u32,
) -> DeadlineTick {
    let Some(late) = now.checked_duration_since(deadline) else {
        return DeadlineTick {
            due: 0,
            next_deadline: deadline,
        };
    };
    let period_ns = period.as_nanos().max(1);
    let elapsed = late.as_nanos() / period_ns + 1;
    if elapsed > u128::from(max_due) {
        return DeadlineTick {
            due: max_due,
            next_deadline: now + period,
        };
    }
    let due = elapsed as u32;
    DeadlineTick {
        due,
        next_deadline: deadline + period * due,
    }
}

pub(super) fn sleep_until(deadline: Instant) {
    let wait = deadline.saturating_duration_since(Instant::now());
    if !wait.is_zero() {
        std::thread::sleep(wait);
    }
}

pub(super) struct CushionPacer {
    period: Duration,
    catchup_tick: Duration,
    period_frames: u64,
    target_frames: u64,
    deadline: Instant,
}

impl CushionPacer {
    pub(super) fn new(period: Duration, period_frames: u64, target_frames: u64, now: Instant) -> Self {
        let catchup_tick = (period / 4).max(Duration::from_millis(1)).min(period);
        Self {
            period,
            catchup_tick,
            period_frames,
            target_frames,
            deadline: now,
        }
    }

    pub(super) fn deadline(&self) -> Instant {
        self.deadline
    }

    /// Returns whether the client should be woken: only while the SDL queue is below the cushion target, and re-checked quickly while a full period short.
    pub(super) fn step(&mut self, now: Instant, queued_frames: u64) -> bool {
        let tick = advance_deadline(self.deadline, now, self.period, 1);
        if tick.due == 0 {
            return false;
        }
        let deficit = queued_frames.saturating_add(self.period_frames) <= self.target_frames;
        self.deadline = if deficit {
            now + self.catchup_tick
        } else {
            tick.next_deadline
        };
        queued_frames < self.target_frames
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PERIOD: Duration = Duration::from_millis(10);
    const PERIOD_FRAMES: u64 = 480;
    const TARGET: u64 = 1200;

    fn pacer(t0: Instant) -> CushionPacer {
        CushionPacer::new(PERIOD, PERIOD_FRAMES, TARGET, t0)
    }

    #[test]
    fn steady_cadence_has_no_drift_despite_late_wakeups() {
        let t0 = Instant::now();
        let mut p = pacer(t0);
        let mut queued = TARGET - 1;
        for n in 0..1000u32 {
            let jitter = Duration::from_micros(u64::from(n % 7) * 120);
            let now = t0 + PERIOD * n + jitter;
            assert!(p.step(now, queued), "tick {n} should wake the client");
            assert_eq!(p.deadline(), t0 + PERIOD * (n + 1));
            queued = TARGET - 1;
        }
    }

    #[test]
    fn early_wakeup_neither_signals_nor_moves_deadline() {
        let t0 = Instant::now();
        let mut p = pacer(t0);
        assert!(p.step(t0, 0));
        let deadline = p.deadline();
        assert!(!p.step(t0 + Duration::from_millis(1), 0));
        assert_eq!(p.deadline(), deadline);
    }

    #[test]
    fn spike_recovery_refills_cushion_with_catchup_ticks() {
        let t0 = Instant::now();
        let mut p = pacer(t0);
        assert!(p.step(t0, TARGET - 1));
        let spike_end = t0 + Duration::from_millis(35);
        assert!(p.step(spike_end, 0));
        let catchup = p.deadline().duration_since(spike_end);
        assert!(catchup < PERIOD, "deficit must re-check faster than one period");
        let mut now = p.deadline();
        let mut queued = PERIOD_FRAMES;
        let mut wakes = 0;
        while p.step(now, queued) {
            wakes += 1;
            queued += PERIOD_FRAMES;
            now = p.deadline();
            assert!(wakes < 10);
        }
        assert!(queued >= TARGET);
        assert!(wakes <= 3);
    }

    #[test]
    fn long_pause_resets_phase_without_burst() {
        let t0 = Instant::now();
        let mut p = pacer(t0);
        let resume = t0 + Duration::from_secs(5);
        assert!(!p.step(resume, TARGET));
        assert_eq!(p.deadline(), resume + PERIOD);
        let tick = advance_deadline(t0, resume, PERIOD, 4);
        assert_eq!(tick.due, 4);
        assert_eq!(tick.next_deadline, resume + PERIOD);
    }

    #[test]
    fn over_queued_stream_is_throttled() {
        let t0 = Instant::now();
        let mut p = pacer(t0);
        for n in 0..50u32 {
            let now = t0 + PERIOD * n;
            assert!(!p.step(now, TARGET + PERIOD_FRAMES * 5), "tick {n}");
            assert_eq!(p.deadline(), now + PERIOD);
        }
        assert!(p.step(t0 + PERIOD * 50, TARGET - 1));
    }

    #[test]
    fn advance_deadline_catches_up_bounded_ticks() {
        let t0 = Instant::now();
        let tick = advance_deadline(t0, t0 + Duration::from_millis(25), PERIOD, 8);
        assert_eq!(tick.due, 3);
        assert_eq!(tick.next_deadline, t0 + Duration::from_millis(30));
        let early = advance_deadline(t0 + PERIOD, t0, PERIOD, 8);
        assert_eq!(early.due, 0);
        assert_eq!(early.next_deadline, t0 + PERIOD);
    }

    #[test]
    fn cushion_frames_scales_with_rate() {
        assert_eq!(cushion_frames(48_000), cushion_ms() * 48);
    }
}

use super::*;

use std::fmt::Write as _;

use larp_gpu_abi::{HangGate, HangReason};

pub(super) const SUMMARY_MAX_ENTRIES: usize = 16;
pub(super) const SUMMARY_MAX_SPANS: usize = 4;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct FlightView {
    pub(super) fence_val: u64,
    pub(super) submission: u64,
    pub(super) backs: Vec<(usize, usize)>,
    pub(super) backs_n: usize,
    pub(super) writes: Vec<(usize, usize)>,
    pub(super) writes_n: usize,
    pub(super) gpu_writes_n: usize,
    pub(super) signals_n: usize,
}

impl FlightView {
    pub(super) fn of(entry: &InFlightSubmit) -> Self {
        let backs = entry
            .backs
            .iter()
            .take(SUMMARY_MAX_SPANS)
            .map(|&(_, dst, [row, rows, pitch])| (dst, dst.saturating_add(backs_span(row, rows, pitch))))
            .collect();
        let writes = entry
            .writes
            .iter()
            .take(SUMMARY_MAX_SPANS)
            .map(|&(dst, _, bytes)| (dst, dst.saturating_add(bytes)))
            .collect();
        Self {
            fence_val: entry.fence_val,
            submission: entry.submission,
            backs,
            backs_n: entry.backs.len(),
            writes,
            writes_n: entry.writes.len(),
            gpu_writes_n: entry.gpu_writes.len(),
            signals_n: entry.signals.len(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ReapingView {
    pub(super) reaping: bool,
    pub(super) signals: usize,
    pub(super) writes: usize,
    pub(super) ranges: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SummaryHead {
    pub(super) reason: HangReason,
    pub(super) device_lost: bool,
    pub(super) fence_value: u64,
    pub(super) completed: u64,
    pub(super) copy_fence_value: u64,
    pub(super) copy_completed: u64,
    pub(super) reaped: u64,
    pub(super) started: u64,
    pub(super) finished: u64,
    pub(super) cur_ring: usize,
    pub(super) frame_latency: u32,
    pub(super) ring_fences: [u64; 3],
    pub(super) reaping: Option<ReapingView>,
}

fn push_spans(out: &mut String, label: &str, n: usize, spans: &[(usize, usize)]) {
    let _ = write!(out, " {label}={n}");
    if spans.is_empty() {
        return;
    }
    out.push_str(" [");
    for (i, (from, to)) in spans.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{from:#x}-{to:#x}");
    }
    if n > spans.len() {
        let _ = write!(out, ", +{}", n - spans.len());
    }
    out.push(']');
}

pub(super) fn format_summary(head: &SummaryHead, views: &[FlightView]) -> Vec<String> {
    let known = |v: u64| if head.device_lost { "?".to_owned() } else { v.to_string() };
    let ring = head.cur_ring % 3;
    let drain = compute_drain_target(head.frame_latency, false, None, head.ring_fences, ring)
        .map_or_else(|| "-".to_owned(), |v| v.to_string());
    let [f0, f1, f2] = head.ring_fences;
    let mut line = format!(
        "host in-flight summary: reason={:?} fence_value={} completed={} copy_fence_value={} copy_completed={} reaped={} started={} finished={} cur_ring={ring} frame_latency={} ring_fences=[{f0}, {f1}, {f2}] drain_target={drain}",
        head.reason,
        head.fence_value,
        known(head.completed),
        head.copy_fence_value,
        known(head.copy_completed),
        head.reaped,
        head.started,
        head.finished,
        head.frame_latency,
    );
    match head.reaping {
        Some(r) => {
            let _ = write!(
                line,
                " in_flight={} reaping={} reaping_signals={} reaping_writes={} reaping_ranges={}",
                views.len(),
                r.reaping,
                r.signals,
                r.writes,
                r.ranges
            );
        }
        None => line.push_str(" in_flight=busy"),
    }
    let mut out = Vec::with_capacity(2 + views.len().min(SUMMARY_MAX_ENTRIES));
    out.push(line);
    for (i, v) in views.iter().take(SUMMARY_MAX_ENTRIES).enumerate() {
        let mut l = format!("host in-flight[{i}]: fence_val={} submission={}", v.fence_val, v.submission);
        push_spans(&mut l, "backs", v.backs_n, &v.backs);
        push_spans(&mut l, "writes", v.writes_n, &v.writes);
        let _ = write!(l, " gpu_writes={} signals={}", v.gpu_writes_n, v.signals_n);
        out.push(l);
    }
    if views.len() > SUMMARY_MAX_ENTRIES {
        out.push(format!(
            "host in-flight: ... +{} more in_flight entries",
            views.len() - SUMMARY_MAX_ENTRIES
        ));
    }
    out
}

impl Host {
    pub(super) fn dump_in_flight_summary(&self, reason: HangReason) -> HangGate {
        let gate = self.hang_latch.gate(reason);
        self.emit_in_flight_summary(reason, gate);
        gate
    }

    pub(super) fn emit_in_flight_summary(&self, reason: HangReason, gate: HangGate) {
        match gate {
            HangGate::Dump => {
                let (head, views) = self.collect_in_flight_summary(reason);
                for line in format_summary(&head, &views) {
                    tracing::error!("{line}");
                }
            }
            HangGate::Notice { suppressed } => {
                tracing::error!(?reason, suppressed, "host in-flight summary latched; suppressing repeats");
            }
            HangGate::Silent => {}
        }
    }

    // Stall/error paths may already hold reap_lock, submit_lock or execute_lock: only try_lock in_flight here.
    fn collect_in_flight_summary(&self, reason: HangReason) -> (SummaryHead, Vec<FlightView>) {
        let device_lost = reason == HangReason::DeviceLost || self.hang_latch.lost_latched();
        let (completed, copy_completed) = if device_lost {
            (0, 0)
        } else {
            (self.completed_fence_value(), self.backend.fence_completed_value(self.copy_fence))
        };
        let (reaping, views) = match self.in_flight.try_lock() {
            Ok(q) => (Some(reaping_view(&q)), q.entries.iter().map(FlightView::of).collect()),
            Err(std::sync::TryLockError::Poisoned(p)) => {
                let q = p.into_inner();
                (Some(reaping_view(&q)), q.entries.iter().map(FlightView::of).collect())
            }
            Err(std::sync::TryLockError::WouldBlock) => (None, Vec::new()),
        };
        let head = SummaryHead {
            reason,
            device_lost,
            fence_value: self.fence_value.load(Ordering::Acquire),
            completed,
            copy_fence_value: self.copy_fence_value.load(Ordering::Acquire),
            copy_completed,
            reaped: self.reaped_fence.load(Ordering::Acquire),
            started: STARTED.load(Ordering::Acquire),
            finished: FINISHED.load(Ordering::Acquire),
            cur_ring: PRESENT_RING_IDX.load(Ordering::Acquire),
            frame_latency: self.sync_config.frame_latency,
            ring_fences: std::array::from_fn(|i| PRESENT_RING_FENCES[i].load(Ordering::Acquire)),
            reaping,
        };
        (head, views)
    }
}

fn reaping_view(q: &InFlightQueue) -> ReapingView {
    ReapingView {
        reaping: q.reaping,
        signals: q.reaping_signals.len(),
        writes: q.reaping_writes.len(),
        ranges: q.reaping_ranges.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(reaping: Option<ReapingView>) -> SummaryHead {
        SummaryHead {
            reason: HangReason::Stall { fence: FenceHandle::from_parts(5, 1), value: 42 },
            device_lost: false,
            fence_value: 50,
            completed: 40,
            copy_fence_value: 9,
            copy_completed: 8,
            reaped: 39,
            started: 120,
            finished: 110,
            cur_ring: 1,
            frame_latency: 1,
            ring_fences: [44, 47, 41],
            reaping,
        }
    }

    fn idle() -> Option<ReapingView> {
        Some(ReapingView { reaping: false, signals: 0, writes: 0, ranges: 0 })
    }

    fn view(fence_val: u64, submission: u64) -> FlightView {
        FlightView { fence_val, submission, ..FlightView::default() }
    }

    #[test]
    fn three_views_render_header_and_entries_oldest_first() {
        let mut first = view(41, 100);
        first.backs = vec![(0x1000, 0x1100)];
        first.backs_n = 1;
        first.writes = vec![(0x9000, 0x9008)];
        first.writes_n = 1;
        first.gpu_writes_n = 2;
        first.signals_n = 3;
        let views = [first, view(42, 101), view(43, 102)];
        let reaping = Some(ReapingView { reaping: true, signals: 1, writes: 2, ranges: 3 });
        let lines = format_summary(&head(reaping), &views);
        assert_eq!(lines.len(), 4);
        let h = &lines[0];
        for want in [
            "reason=Stall {",
            "value: 42",
            "fence_value=50",
            "completed=40",
            "copy_fence_value=9",
            "copy_completed=8",
            "reaped=39",
            "started=120",
            "finished=110",
            "cur_ring=1",
            "frame_latency=1",
            "ring_fences=[44, 47, 41]",
            "drain_target=44",
            "in_flight=3",
            "reaping=true",
            "reaping_signals=1",
            "reaping_writes=2",
            "reaping_ranges=3",
        ] {
            assert!(h.contains(want), "missing {want:?} in {h}");
        }
        assert_eq!(
            lines[1],
            "host in-flight[0]: fence_val=41 submission=100 backs=1 [0x1000-0x1100] writes=1 [0x9000-0x9008] gpu_writes=2 signals=3"
        );
        assert_eq!(lines[2], "host in-flight[1]: fence_val=42 submission=101 backs=0 writes=0 gpu_writes=0 signals=0");
        assert!(lines[3].starts_with("host in-flight[2]: fence_val=43 submission=102"));
    }

    #[test]
    fn ring_index_wraps_and_drain_target_follows_latency() {
        let mut h = head(idle());
        h.cur_ring = 5;
        let lines = format_summary(&h, &[]);
        assert!(lines[0].contains("cur_ring=2"), "{}", lines[0]);
        assert!(lines[0].contains("drain_target=47"), "{}", lines[0]);
        h.frame_latency = 2;
        h.cur_ring = 2;
        assert!(format_summary(&h, &[])[0].contains("drain_target=44"));
        h.frame_latency = 0;
        assert!(format_summary(&h, &[])[0].contains("drain_target=-"));
        h.frame_latency = 1;
        h.ring_fences = [0, 0, 0];
        assert!(format_summary(&h, &[])[0].contains("drain_target=-"));
    }

    #[test]
    fn device_lost_prints_unknown_completed_values() {
        let mut h = head(idle());
        h.reason = HangReason::DeviceLost;
        h.device_lost = true;
        h.completed = 0;
        h.copy_completed = 0;
        let line = &format_summary(&h, &[])[0];
        assert!(line.contains("reason=DeviceLost"), "{line}");
        assert!(line.contains(" completed=?"), "{line}");
        assert!(line.contains("copy_completed=?"), "{line}");
        assert!(!line.contains("completed=0"), "{line}");
        assert!(line.contains("fence_value=50"), "{line}");
    }

    #[test]
    fn busy_queue_still_emits_atomics_header() {
        let lines = format_summary(&head(None), &[]);
        assert_eq!(lines.len(), 1);
        assert!(lines[0].ends_with(" in_flight=busy"), "{}", lines[0]);
        assert!(!lines[0].contains("reaping="), "{}", lines[0]);
        assert!(lines[0].contains("reaped=39"), "{}", lines[0]);
    }

    #[test]
    fn more_than_sixteen_entries_truncate_with_trailer() {
        let views: Vec<FlightView> = (0..20).map(|i| view(100 + i, 200 + i)).collect();
        let lines = format_summary(&head(idle()), &views);
        assert_eq!(lines.len(), 1 + SUMMARY_MAX_ENTRIES + 1);
        assert!(lines[0].contains("in_flight=20"), "{}", lines[0]);
        assert!(lines[1].contains("fence_val=100 "));
        assert!(lines[SUMMARY_MAX_ENTRIES].starts_with("host in-flight[15]: fence_val=115 "));
        assert_eq!(lines[SUMMARY_MAX_ENTRIES + 1], "host in-flight: ... +4 more in_flight entries");
        let exact: Vec<FlightView> = (0..16).map(|i| view(i, i)).collect();
        assert_eq!(format_summary(&head(idle()), &exact).len(), 17);
    }

    #[test]
    fn span_overflow_shows_remaining_count() {
        let mut v = view(1, 1);
        v.backs = vec![(0x10, 0x20); SUMMARY_MAX_SPANS];
        v.backs_n = 7;
        let line = &format_summary(&head(idle()), &[v])[1];
        assert!(line.contains("backs=7 [0x10-0x20, 0x10-0x20, 0x10-0x20, 0x10-0x20, +3]"), "{line}");
    }

    #[test]
    fn backend_errors_classify_device_lost_apart_from_other_errors() {
        use larp_gpu_abi::BackendError;
        assert_eq!(hang_reason_for(&BackendError::DeviceLost("x".into())), HangReason::DeviceLost);
        assert_eq!(hang_reason_for(&BackendError::Driver { code: -4, message: "x".into() }), HangReason::Error);
        assert_eq!(hang_reason_for(&BackendError::InvalidHandle("fence")), HangReason::Error);
    }

    #[test]
    fn flight_view_extracts_capped_spans_and_counts() {
        let mut entry = InFlightSubmit { fence_val: 77, submission: 9, ..InFlightSubmit::default() };
        for i in 0..6usize {
            entry.backs.push((
                OwnedBuffer::new(BufferId::from_parts(i as u32 + 1, 1)),
                0x10_000 * (i + 1),
                [100, 3, 256],
            ));
        }
        entry.backs.push((OwnedBuffer::new(BufferId::from_parts(99, 1)), 0x5000, [0, 4, 256]));
        entry.writes.push((0x9000, crate::queue::Written::Value(5), 8));
        entry.writes.push((0xa000, crate::queue::Written::Value(6), 4));
        entry.signals.push((0x1234, 3));
        let v = FlightView::of(&entry);
        assert_eq!(v.fence_val, 77);
        assert_eq!(v.submission, 9);
        assert_eq!(v.backs_n, 7);
        assert_eq!(v.backs.len(), SUMMARY_MAX_SPANS);
        assert_eq!(v.backs[0], (0x10_000, 0x10_000 + 2 * 256 + 100));
        assert_eq!(v.backs[3], (0x40_000, 0x40_000 + backs_span(100, 3, 256)));
        assert_eq!(v.writes, vec![(0x9000, 0x9008), (0xa000, 0xa004)]);
        assert_eq!(v.writes_n, 2);
        assert_eq!(v.gpu_writes_n, 0);
        assert_eq!(v.signals_n, 1);
        let mut zero = InFlightSubmit::default();
        zero.backs.push((OwnedBuffer::new(BufferId::from_parts(98, 1)), 0x5000, [0, 4, 256]));
        assert_eq!(FlightView::of(&zero).backs, vec![(0x5000, 0x5000)]);
        std::mem::forget(std::mem::take(&mut entry.backs));
        std::mem::forget(std::mem::take(&mut zero.backs));
    }
}

use std::collections::HashMap;
use std::fmt::Write as _;

use larp_gpu_abi::FenceHandle;

pub const SUBMIT_RING_LEN: usize = 64;
pub const REC_SEMS: usize = 4;
pub const REC_CMDS: usize = 4;

#[derive(Clone, Copy, Debug, Default)]
pub struct SubmitRecord {
    pub seq: u64,
    pub queue: u8,
    pub cmd_count: u32,
    pub cmds: [u64; REC_CMDS],
    pub wait_count: u32,
    pub wait_more: u32,
    pub waits: [Option<(FenceHandle, u64)>; REC_SEMS],
    pub signal_count: u32,
    pub signal_more: u32,
    pub signals: [Option<(FenceHandle, u64)>; REC_SEMS],
    pub bin_waits: u32,
    pub bin_signals: u32,
    pub submit_seq: u64,
    pub last_marker_id: u32,
    pub result_raw: i32,
}

impl SubmitRecord {
    pub fn recorded_cmds(&self) -> &[u64] {
        &self.cmds[..(self.cmd_count as usize).min(REC_CMDS)]
    }
}

pub struct SubmitRing {
    recs: [SubmitRecord; SUBMIT_RING_LEN],
    next_seq: u64,
}

impl SubmitRing {
    pub fn new() -> Self {
        Self {
            recs: [SubmitRecord::default(); SUBMIT_RING_LEN],
            next_seq: 1,
        }
    }

    pub fn push(&mut self, mut rec: SubmitRecord) {
        rec.seq = self.next_seq;
        self.recs[(self.next_seq - 1) as usize % SUBMIT_RING_LEN] = rec;
        self.next_seq += 1;
    }

    pub fn snapshot(&self) -> ([SubmitRecord; SUBMIT_RING_LEN], usize) {
        let pushed = (self.next_seq - 1) as usize;
        let count = pushed.min(SUBMIT_RING_LEN);
        let mut out = [SubmitRecord::default(); SUBMIT_RING_LEN];
        let first = pushed - count;
        for (i, slot) in out.iter_mut().take(count).enumerate() {
            *slot = self.recs[(first + i) % SUBMIT_RING_LEN];
        }
        (out, count)
    }
}

impl Default for SubmitRing {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SemState {
    Value(u64),
    Destroyed,
    QueryFailed(i32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SemVerdict {
    pub fence: FenceHandle,
    pub target: u64,
    pub state: SemState,
    pub satisfied: Option<bool>,
}

#[derive(Clone, Copy, Debug)]
pub struct SubmitVerdict {
    pub rec: SubmitRecord,
    pub waits: [Option<SemVerdict>; REC_SEMS],
    pub signals: [Option<SemVerdict>; REC_SEMS],
    pub incomplete: bool,
    pub blocked: bool,
}

impl SubmitVerdict {
    pub fn state_tag(&self) -> &'static str {
        if self.rec.result_raw != 0 {
            "SUBMIT_FAILED"
        } else if self.blocked {
            "BLOCKED_WAIT"
        } else if self.incomplete {
            "INCOMPLETE_SIGNAL"
        } else if self.has_unknown() {
            "UNKNOWN"
        } else {
            "COMPLETE"
        }
    }

    pub fn has_unknown(&self) -> bool {
        self.waits
            .iter()
            .chain(self.signals.iter())
            .flatten()
            .any(|s| s.satisfied.is_none())
    }

    pub fn has_destroyed(&self) -> bool {
        self.waits
            .iter()
            .chain(self.signals.iter())
            .flatten()
            .any(|s| s.state == SemState::Destroyed)
    }
}

pub fn classify_submits(
    recs: &[SubmitRecord],
    mut query: impl FnMut(FenceHandle) -> SemState,
) -> Vec<SubmitVerdict> {
    let mut memo: HashMap<FenceHandle, SemState> = HashMap::new();
    let mut judge = |slots: &[Option<(FenceHandle, u64)>; REC_SEMS], count: u32| {
        let mut out = [None; REC_SEMS];
        let recorded = (count as usize).min(REC_SEMS);
        for (dst, src) in out.iter_mut().zip(slots).take(recorded) {
            let Some((fence, target)) = *src else {
                continue;
            };
            let state = *memo.entry(fence).or_insert_with(|| query(fence));
            let satisfied = match state {
                SemState::Value(cur) => Some(cur >= target),
                SemState::Destroyed | SemState::QueryFailed(_) => None,
            };
            *dst = Some(SemVerdict {
                fence,
                target,
                state,
                satisfied,
            });
        }
        out
    };
    recs.iter()
        .map(|rec| {
            let waits = judge(&rec.waits, rec.wait_count);
            let signals = judge(&rec.signals, rec.signal_count);
            let unmet = |sems: &[Option<SemVerdict>; REC_SEMS]| {
                sems.iter().flatten().any(|s| s.satisfied == Some(false))
            };
            SubmitVerdict {
                rec: *rec,
                blocked: unmet(&waits),
                incomplete: rec.result_raw != 0 || unmet(&signals),
                waits,
                signals,
            }
        })
        .collect()
}

pub fn prev_marker_hi_for_cmd(recs: &[SubmitRecord], idx: usize, cmd: u64) -> u32 {
    recs[..idx]
        .iter()
        .rev()
        .find(|r| r.recorded_cmds().contains(&cmd))
        .map_or(0, |r| r.last_marker_id)
}

fn queue_name(raw: u8) -> String {
    match raw {
        0 => "Graphics".to_string(),
        1 => "Compute".to_string(),
        2 => "Copy".to_string(),
        other => format!("q{other}"),
    }
}

fn write_sems(
    out: &mut String,
    key: &str,
    sems: &[Option<SemVerdict>; REC_SEMS],
    more: u32,
    unmet: &str,
) {
    let _ = write!(out, " {key}=[");
    for (i, s) in sems.iter().flatten().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let idx = s.fence.index();
        let _ = match s.state {
            SemState::Value(cur) => {
                let tag = if cur >= s.target { "OK" } else { unmet };
                write!(out, "f#{idx}:{cur}/{} {tag}", s.target)
            }
            SemState::Destroyed => write!(out, "f#{idx}:?/{} DESTROYED", s.target),
            SemState::QueryFailed(r) => write!(out, "f#{idx}:?/{} ERR({r})", s.target),
        };
    }
    out.push(']');
    if more > 0 {
        let _ = write!(out, "+{more}");
    }
}

pub fn format_verdict_line(v: &SubmitVerdict, marker_span: Option<(u32, u32)>) -> String {
    let rec = &v.rec;
    let mut out = format!(
        "seq={} crumb_seq={} queue={} cmd_count={} cmds=[",
        rec.seq,
        rec.submit_seq,
        queue_name(rec.queue),
        rec.cmd_count
    );
    for (i, c) in rec.recorded_cmds().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{c:#x}");
    }
    out.push(']');
    write_sems(&mut out, "waits", &v.waits, rec.wait_more, "BLOCKED");
    write_sems(&mut out, "signals", &v.signals, rec.signal_more, "PENDING");
    let _ = write!(out, " bin_w={} bin_s={}", rec.bin_waits, rec.bin_signals);
    if let Some((first, last)) = marker_span {
        let _ = write!(out, " marker_span=[{first},{last}]");
    }
    if rec.result_raw != 0 {
        let _ = write!(out, " result={}", rec.result_raw);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(idx: u32) -> FenceHandle {
        FenceHandle::from_parts(idx, 1)
    }

    fn rec(waits: &[(FenceHandle, u64)], signals: &[(FenceHandle, u64)]) -> SubmitRecord {
        let mut r = SubmitRecord {
            wait_count: waits.len() as u32,
            wait_more: waits.len().saturating_sub(REC_SEMS) as u32,
            signal_count: signals.len() as u32,
            signal_more: signals.len().saturating_sub(REC_SEMS) as u32,
            ..Default::default()
        };
        for (dst, w) in r.waits.iter_mut().zip(waits) {
            *dst = Some(*w);
        }
        for (dst, s) in r.signals.iter_mut().zip(signals) {
            *dst = Some(*s);
        }
        r
    }

    fn values(table: &[(FenceHandle, SemState)]) -> impl FnMut(FenceHandle) -> SemState + '_ {
        move |h| {
            table
                .iter()
                .find(|(k, _)| *k == h)
                .map_or(SemState::Destroyed, |(_, v)| *v)
        }
    }

    #[test]
    fn ring_snapshot_is_oldest_to_newest_and_wraps() {
        let mut ring = SubmitRing::new();
        assert_eq!(ring.snapshot().1, 0);
        for i in 0..70u64 {
            ring.push(SubmitRecord {
                submit_seq: i,
                ..Default::default()
            });
        }
        let (snap, n) = ring.snapshot();
        assert_eq!(n, SUBMIT_RING_LEN);
        let seqs: Vec<u64> = snap[..n].iter().map(|r| r.seq).collect();
        assert_eq!(seqs, (7..=70).collect::<Vec<u64>>());
        assert_eq!(snap[0].submit_seq, 6);
    }

    #[test]
    fn ring_partial_fill_starts_at_one() {
        let mut ring = SubmitRing::new();
        for _ in 0..3 {
            ring.push(SubmitRecord::default());
        }
        let (snap, n) = ring.snapshot();
        assert_eq!(n, 3);
        assert_eq!([snap[0].seq, snap[1].seq, snap[2].seq], [1, 2, 3]);
    }

    #[test]
    fn unsatisfied_wait_is_blocked_deadlock() {
        let recs = [rec(&[(f(1), 10)], &[(f(2), 5)])];
        let table = [(f(1), SemState::Value(9)), (f(2), SemState::Value(4))];
        let v = classify_submits(&recs, values(&table));
        assert!(v[0].blocked);
        assert!(v[0].incomplete);
        assert_eq!(v[0].waits[0].unwrap().satisfied, Some(false));
        assert_eq!(v[0].state_tag(), "BLOCKED_WAIT");
        let line = format_verdict_line(&v[0], None);
        assert!(line.contains("waits=[f#1:9/10 BLOCKED]"), "{line}");
        assert!(line.contains("signals=[f#2:4/5 PENDING]"), "{line}");
    }

    #[test]
    fn satisfied_waits_with_pending_signal_is_gpu_hang() {
        let recs = [rec(&[(f(1), 10), (f(3), 2)], &[(f(2), 5)])];
        let table = [
            (f(1), SemState::Value(10)),
            (f(2), SemState::Value(4)),
            (f(3), SemState::Value(7)),
        ];
        let v = classify_submits(&recs, values(&table));
        assert!(!v[0].blocked);
        assert!(v[0].incomplete);
        assert_eq!(v[0].state_tag(), "INCOMPLETE_SIGNAL");
        let line = format_verdict_line(&v[0], Some((100, 120)));
        assert!(line.contains("waits=[f#1:10/10 OK,f#3:7/2 OK]"), "{line}");
        assert!(line.contains("marker_span=[100,120]"), "{line}");
        assert!(!line.contains("result="), "{line}");
    }

    #[test]
    fn completed_submit_is_neither_blocked_nor_incomplete() {
        let recs = [rec(&[(f(1), 3)], &[(f(2), 5)])];
        let table = [(f(1), SemState::Value(3)), (f(2), SemState::Value(6))];
        let v = classify_submits(&recs, values(&table));
        assert!(!v[0].blocked);
        assert!(!v[0].incomplete);
        assert_eq!(v[0].state_tag(), "COMPLETE");
        assert!(!v[0].has_unknown());
        assert_eq!(v[0].signals[0].unwrap().satisfied, Some(true));
    }

    #[test]
    fn failed_submit_is_incomplete() {
        let mut r = rec(&[], &[(f(2), 5)]);
        r.result_raw = -4;
        let table = [(f(2), SemState::Value(9))];
        let v = classify_submits(&[r], values(&table));
        assert!(v[0].incomplete);
        assert!(!v[0].blocked);
        assert_eq!(v[0].state_tag(), "SUBMIT_FAILED");
        assert!(format_verdict_line(&v[0], None).ends_with(" result=-4"));
    }

    #[test]
    fn destroyed_semaphore_is_unknown_not_satisfied() {
        let recs = [rec(&[(f(1), 10)], &[(f(2), 5)])];
        let table = [(f(2), SemState::Value(5))];
        let v = classify_submits(&recs, values(&table));
        let w = v[0].waits[0].unwrap();
        assert_eq!(w.state, SemState::Destroyed);
        assert_eq!(w.satisfied, None);
        assert!(!v[0].blocked);
        assert!(!v[0].incomplete);
        assert!(v[0].has_destroyed());
        assert!(v[0].has_unknown());
        assert_eq!(v[0].state_tag(), "UNKNOWN");
        let line = format_verdict_line(&v[0], None);
        assert!(line.contains("waits=[f#1:?/10 DESTROYED]"), "{line}");
    }

    #[test]
    fn query_failure_propagates_without_satisfying() {
        let recs = [rec(&[(f(1), 10)], &[(f(2), 5)])];
        let table = [
            (f(1), SemState::QueryFailed(-4)),
            (f(2), SemState::QueryFailed(-4)),
        ];
        let v = classify_submits(&recs, values(&table));
        assert_eq!(v[0].waits[0].unwrap().state, SemState::QueryFailed(-4));
        assert_eq!(v[0].waits[0].unwrap().satisfied, None);
        assert_eq!(v[0].signals[0].unwrap().satisfied, None);
        assert!(!v[0].blocked);
        assert!(!v[0].incomplete);
        assert!(!v[0].has_destroyed());
        assert!(v[0].has_unknown());
        assert_eq!(v[0].state_tag(), "UNKNOWN");
        let line = format_verdict_line(&v[0], None);
        assert!(line.contains("waits=[f#1:?/10 ERR(-4)]"), "{line}");
        assert!(line.contains("signals=[f#2:?/5 ERR(-4)]"), "{line}");
    }

    #[test]
    fn each_fence_is_queried_once_across_the_ring() {
        let recs: Vec<SubmitRecord> = (0..SUBMIT_RING_LEN as u64)
            .map(|i| rec(&[(f(1), i)], &[(f(2), i + 1)]))
            .collect();
        let mut calls = 0usize;
        let v = classify_submits(&recs, |h| {
            calls += 1;
            SemState::Value(if h == f(1) { 100 } else { 30 })
        });
        assert_eq!(calls, 2);
        assert_eq!(v.len(), SUBMIT_RING_LEN);
        assert!(v.iter().all(|x| !x.blocked));
        assert_eq!(
            v.iter().filter(|x| x.incomplete).count(),
            SUBMIT_RING_LEN - 30
        );
    }

    #[test]
    fn overflow_counts_render_as_more_suffix() {
        let waits: Vec<_> = (1..=6).map(|i| (f(i), 1)).collect();
        let signals: Vec<_> = (11..=15).map(|i| (f(i), 1)).collect();
        let mut r = rec(&waits, &signals);
        r.queue = 2;
        r.cmd_count = 6;
        r.cmds = [0x10, 0x20, 0x30, 0x40];
        r.bin_waits = 1;
        r.bin_signals = 2;
        r.seq = 9;
        r.submit_seq = 33;
        let v = classify_submits(&[r], |_| SemState::Value(1));
        assert_eq!(v[0].waits.iter().flatten().count(), REC_SEMS);
        let line = format_verdict_line(&v[0], None);
        assert!(
            line.starts_with(
                "seq=9 crumb_seq=33 queue=Copy cmd_count=6 cmds=[0x10,0x20,0x30,0x40]"
            ),
            "{line}"
        );
        assert!(line.contains("f#4:1/1 OK]+2 signals="), "{line}");
        assert!(line.contains("f#14:1/1 OK]+1 bin_w=1 bin_s=2"), "{line}");
        assert!(!line.contains("marker_span"), "{line}");
    }

    #[test]
    fn counts_bound_recorded_slots_and_unknown_queue_is_raw() {
        let mut r = rec(&[(f(1), 5)], &[]);
        r.wait_count = 0;
        r.queue = 7;
        let mut calls = 0usize;
        let v = classify_submits(&[r], |_| {
            calls += 1;
            SemState::Value(0)
        });
        assert_eq!(calls, 0);
        assert!(!v[0].blocked);
        let line = format_verdict_line(&v[0], None);
        assert!(
            line.contains("queue=q7 cmd_count=0 cmds=[] waits=[] signals=[]"),
            "{line}"
        );
    }

    #[test]
    fn prev_marker_hi_for_cmd_uses_newest_earlier_record_with_that_cmd() {
        let mk = |cmds: &[u64], last: u32| {
            let mut r = SubmitRecord {
                cmd_count: cmds.len() as u32,
                last_marker_id: last,
                ..Default::default()
            };
            r.cmds[..cmds.len()].copy_from_slice(cmds);
            r
        };
        let recs = [
            mk(&[0xA], 10),
            mk(&[0xB], 20),
            mk(&[0xA, 0xC], 30),
            mk(&[], 35),
            mk(&[0xC], 40),
            mk(&[0xD], 50),
        ];
        assert_eq!(prev_marker_hi_for_cmd(&recs, 0, 0xA), 0);
        assert_eq!(prev_marker_hi_for_cmd(&recs, 2, 0xA), 10);
        assert_eq!(prev_marker_hi_for_cmd(&recs, 2, 0xC), 0);
        assert_eq!(prev_marker_hi_for_cmd(&recs, 4, 0xC), 30);
        assert_eq!(prev_marker_hi_for_cmd(&recs, 5, 0xD), 0);
        assert_eq!(prev_marker_hi_for_cmd(&recs, 6, 0xB), 20);
    }

    #[test]
    fn prev_marker_hi_for_cmd_isolates_cmds_in_one_submit() {
        let (cmd_a, cmd_b) = (0xA0, 0xB0);
        let mut first = SubmitRecord {
            cmd_count: 1,
            last_marker_id: 500,
            ..Default::default()
        };
        first.cmds[0] = cmd_a;
        let mut both = SubmitRecord {
            cmd_count: 2,
            last_marker_id: 900,
            ..Default::default()
        };
        both.cmds[..2].copy_from_slice(&[cmd_a, cmd_b]);
        let recs = [first, both];
        assert_eq!(prev_marker_hi_for_cmd(&recs, 1, cmd_a), 500);
        assert_eq!(prev_marker_hi_for_cmd(&recs, 1, cmd_b), 0);
    }
}

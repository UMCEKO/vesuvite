use super::*;
use crate::diag::{
    SUBMIT_RING_LEN, SemState, SubmitRecord, classify_submits, format_verdict_line,
    prev_marker_hi_for_cmd,
};

const MAX_FLAGGED_SUBMITS: usize = 16;
const TAIL_SUBMITS: usize = 4;

impl VkDevice {
    pub(super) fn dump_submit_section(&self) {
        let (buf, len) = self.busy_tracker.ring_snapshot();
        let recs = &buf[..len];
        if recs.is_empty() {
            tracing::error!("vk gpu hang diagnostics: submit ring empty");
            return;
        }
        let verdicts = classify_submits(recs, |fence| {
            let value = self.fences.with(
                fence,
                |h| (h.index(), h.generation()),
                |sem| unsafe { self.raw.get_semaphore_counter_value(*sem) },
            );
            match value {
                None => SemState::Destroyed,
                Some(Ok(v)) => SemState::Value(v),
                Some(Err(e)) => SemState::QueryFailed(e.as_raw()),
            }
        });
        let incomplete = verdicts.iter().filter(|v| v.incomplete).count();
        let blocked = verdicts.iter().filter(|v| v.blocked).count();
        let destroyed = verdicts.iter().filter(|v| v.has_destroyed()).count();
        let unknown = verdicts
            .iter()
            .filter(|v| v.state_tag() == "UNKNOWN")
            .count();
        tracing::error!(
            total = len,
            incomplete,
            blocked,
            destroyed,
            unknown,
            "vk gpu hang diagnostics: submit ring summary"
        );
        let flagged = (0..len)
            .rev()
            .filter(|&i| verdicts[i].incomplete || verdicts[i].blocked)
            .take(MAX_FLAGGED_SUBMITS);
        let tail = (0..len).rev().take(TAIL_SUBMITS);
        let mut logged = [false; SUBMIT_RING_LEN];
        for i in flagged.chain(tail) {
            if std::mem::replace(&mut logged[i], true) {
                continue;
            }
            let v = &verdicts[i];
            let span = self.submit_marker_span(recs, i);
            tracing::error!(
                state = v.state_tag(),
                submit = %format_verdict_line(v, span),
                "vk gpu hang diagnostics: submit"
            );
        }
    }

    fn submit_marker_span(&self, recs: &[SubmitRecord], idx: usize) -> Option<(u32, u32)> {
        let rec = &recs[idx];
        let mut span: Option<(u32, u32)> = None;
        for &cmd in rec.recorded_cmds() {
            let after = prev_marker_hi_for_cmd(recs, idx, cmd);
            let first = self
                .diag
                .pending_for_cmd(cmd, after, rec.last_marker_id, 1)
                .first()
                .map(|m| m.0);
            let last = self
                .diag
                .recent_for_cmd(cmd, rec.last_marker_id, 1)
                .last()
                .map(|m| m.0)
                .filter(|&id| id > after);
            if let (Some(lo), Some(hi)) = (first, last) {
                span = Some(span.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
            }
        }
        span
    }
}

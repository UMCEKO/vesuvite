#[allow(unused_imports)]
use super::*;

use larp_gpu_abi::{BackendError, HangGate, HangReason};

static AFTER_CLAMPED: AtomicU64 = AtomicU64::new(0);

pub(super) fn hang_reason_for(e: &BackendError) -> HangReason {
    match e {
        BackendError::DeviceLost(_) => HangReason::DeviceLost,
        _ => HangReason::Error,
    }
}

impl Host {
    fn dump_backend_unless_lost(&self, reason: HangReason) {
        if reason != HangReason::DeviceLost {
            self.backend.dump_gpu_hang_diagnostics_for(reason);
        }
    }

    fn summarize_submit_err<T>(&self, res: BackendResult<T>) -> BackendResult<T> {
        if let Err(e) = &res {
            self.dump_in_flight_summary(hang_reason_for(e));
        }
        res
    }

    pub(super) fn wait_fence_lists(&self, value: u64, lists: &[&HostList]) -> bool {
        let mut ok = true;
        if self.completed_fence_value() < value {
            let mut warned = false;
            loop {
                match self.backend.fence_wait_cpu(self.fence, value, 10_000_000_000) {
                    Ok(true) => break,
                    Ok(false) => {
                        if !warned {
                            warned = true;
                            let reason = HangReason::Stall { fence: self.fence, value };
                            let gate = self.hang_latch.gate(reason);
                            if gate == HangGate::Dump {
                                tracing::error!(fence = value, completed = self.completed_fence_value(), lists = lists.len(), "host: wait_fence stalled >10s");
                                for (i, l) in lists.iter().enumerate() {
                                    let pipes = l.pipeline_names();
                                    tracing::error!(list_index = i, count = pipes.len(), ?pipes, "host: stalled list pipelines");
                                }
                            }
                            self.backend.dump_gpu_hang_diagnostics_for(reason);
                            self.emit_in_flight_summary(reason, gate);
                        }
                    }
                    Err(e) => {
                        let reason = hang_reason_for(&e);
                        let gate = self.hang_latch.gate(reason);
                        if gate == HangGate::Dump {
                            tracing::error!(fence = value, error = %e, "host: fence_wait_cpu error");
                        }
                        self.dump_backend_unless_lost(reason);
                        self.emit_in_flight_summary(reason, gate);
                        ok = false;
                        break;
                    }
                }
            }
        }
        ok
    }

    pub(super) fn submit_graphics_raw(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        wait_copy: bool,
        track_gfx_work: bool,
    ) -> BackendResult<u64> {
        self.submit_graphics_tagged(queue, lists, wait_copy, track_gfx_work, SubmitSource::Other)
    }

    pub(super) fn submit_graphics_tagged(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        wait_copy: bool,
        track_gfx_work: bool,
        source: SubmitSource,
    ) -> BackendResult<u64> {
        self.submit_graphics_after(queue, lists, wait_copy, track_gfx_work, source, 0)
    }

    pub(super) fn submit_graphics_after(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        wait_copy: bool,
        track_gfx_work: bool,
        source: SubmitSource,
        after: u64,
    ) -> BackendResult<u64> {
        let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        let cur = self.fence_value.load(Ordering::Acquire);
        let mut last_q = self.last_queue.lock().unwrap_or_else(|e| e.into_inner());
        let plan = plan_gfx_submit(GfxSubmitInput {
            queue,
            cur,
            after,
            pending_copy: self.copy_fence_value.load(Ordering::Acquire),
            waited_copy: self.gfx_waited_copy.load(Ordering::Acquire),
            wait_copy,
            track_gfx_work,
        });
        if plan.after_clamped {
            AFTER_CLAMPED.fetch_add(1, Ordering::Relaxed);
            tracing::error!(after, cur, "submit_graphics_after: after exceeded submitted timeline value; clamped to cur");
        }
        let mut wait_buf = [(self.fence, 0u64); 2];
        let mut wait_len = 0usize;
        if let Some(value) = plan.wait_timeline {
            wait_buf[wait_len] = (self.fence, value);
            wait_len += 1;
        }
        if let Some(value) = plan.wait_copy_value {
            wait_buf[wait_len] = (self.copy_fence, value);
            wait_len += 1;
        }
        let st = Instant::now();
        let submit_res = self.backend.queue_submit(queue, lists, &wait_buf[..wait_len], &[(self.fence, plan.next)]);
        PROF_EXEC_SUBMIT_NS.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.summarize_submit_err(submit_res)?;
        self.fence_value.store(plan.next, Ordering::Release);
        if let Some(value) = plan.new_gfx_submitted {
            self.gfx_submitted_value.store(value, Ordering::Release);
        }
        if let Some(value) = plan.new_waited_copy {
            self.gfx_waited_copy.store(value, Ordering::Release);
        }
        *last_q = (Some(queue), false);
        SUBMIT_TALLY.note(source);
        Ok(plan.next)
    }

    pub(crate) fn submit(&self, queue: QueueKind, lists: &[CmdListHandle]) -> BackendResult<u64> {
        self.submit_as(queue, lists, SubmitSource::Other)
    }

    pub(super) fn submit_as(&self, queue: QueueKind, lists: &[CmdListHandle], source: SubmitSource) -> BackendResult<u64> {
        self.submit_graphics_tagged(queue, lists, true, true, source)
    }

    pub(super) fn submit_as_after(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        source: SubmitSource,
        after: u64,
    ) -> BackendResult<u64> {
        self.submit_graphics_after(queue, lists, true, true, source, after)
    }

    pub(super) fn wait_copy_fence(&self, value: u64) {
        if value == 0 || self.backend.fence_completed_value(self.copy_fence) >= value {
            return;
        }
        let reason = match self.backend.fence_wait_cpu(self.copy_fence, value, 5_000_000_000) {
            Ok(true) => return,
            Ok(false) => HangReason::Stall { fence: self.copy_fence, value },
            Err(e) => {
                let reason = hang_reason_for(&e);
                let gate = self.hang_latch.gate(reason);
                if gate == HangGate::Dump {
                    tracing::error!(copy_fence = value, error = %e, "host: copy fence_wait_cpu error");
                }
                self.dump_backend_unless_lost(reason);
                self.emit_in_flight_summary(reason, gate);
                return;
            }
        };
        let gate = self.hang_latch.gate(reason);
        if gate == HangGate::Dump {
            tracing::error!(copy_fence = value, completed = self.backend.fence_completed_value(self.copy_fence), "host: copy fence wait stalled >5s");
        }
        self.backend.dump_gpu_hang_diagnostics_for(reason);
        self.emit_in_flight_summary(reason, gate);
    }

    #[inline]
    pub(super) fn has_unwaited_copy(&self) -> bool {
        self.copy_fence_value.load(Ordering::Acquire) > self.gfx_waited_copy.load(Ordering::Acquire)
    }

    pub(super) fn submit_copy(
        &self,
        cmd: CmdListHandle,
        phase_count: usize,
        had_leading_waw: bool,
    ) -> BackendResult<Option<u64>> {
        let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        let sparse_sent = self.sparse_fence_value.load(Ordering::Acquire);
        let sparse_waited = self.sparse_waited_by_copy.load(Ordering::Acquire);
        let prior_gfx_value = self.gfx_submitted_value.load(Ordering::Acquire);
        let pending_copy = self.copy_fence_value.load(Ordering::Acquire);
        let waited_copy = self.gfx_waited_copy.load(Ordering::Acquire);
        let has_unwaited_copy = pending_copy > waited_copy;
        let plan = plan_copy_sync(CopySyncInput {
            phase_count,
            sparse_sent,
            sparse_waited,
            prior_gfx_value,
            has_unwaited_copy,
        });
        if !plan.submit_copy {
            return Ok(None);
        }
        let next_copy = pending_copy + 1;
        let mut wait_buf = [(self.fence, 0u64); 2];
        let mut wait_len = 0usize;
        if let Some(gfx_wait) = plan.combined_gfx_wait() {
            wait_buf[wait_len] = (self.fence, gfx_wait);
            wait_len += 1;
        }
        if plan.leading_waw_barrier && !had_leading_waw {
            wait_buf[wait_len] = (self.copy_fence, pending_copy);
            wait_len += 1;
        }
        let st = Instant::now();
        let submit_res = self.backend.queue_submit(
            QueueKind::Copy,
            &[cmd],
            &wait_buf[..wait_len],
            &[(self.copy_fence, next_copy)],
        );
        PROF_EXEC_SUBMIT_NS.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.summarize_submit_err(submit_res)?;
        SUBMIT_TALLY.note(SubmitSource::Copy);
        if plan.gfx_wait_copy {
            self.copy_fence_value.store(next_copy, Ordering::Release);
        }
        if let Some(sv) = plan.wait_sparse {
            self.sparse_waited_by_copy.fetch_max(sv, Ordering::Release);
            let tiles = self.tiles_sent.load(Ordering::Acquire);
            if tiles > self.tiles_waited.load(Ordering::Acquire) && sv >= tiles {
                self.tiles_waited.store(tiles, Ordering::Release);
                crate::pieces::copies_waited();
            }
        }
        Ok(Some(next_copy))
    }

    pub(crate) fn bind_sparse(&self, queue: QueueKind, ops: &[larp_gpu_abi::SparseBindOp]) -> BackendResult<u64> {
        let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut cur = self.fence_value.load(Ordering::Acquire);
        let mut last_q = self.last_queue.lock().unwrap_or_else(|e| e.into_inner());
        let pending_copy = self.copy_fence_value.load(Ordering::Acquire);
        let waited_copy = self.gfx_waited_copy.load(Ordering::Acquire);
        if sparse_needs_copy_bridge(pending_copy, waited_copy) {
            let bridge_v = cur + 1;
            let mut wait_buf = [(self.fence, 0u64); 2];
            let mut wait_len = 0usize;
            if cur > 0 {
                wait_buf[wait_len] = (self.fence, cur);
                wait_len += 1;
            }
            wait_buf[wait_len] = (self.copy_fence, pending_copy);
            wait_len += 1;
            let bridge_res =
                self.backend.queue_submit(QueueKind::Graphics, &[], &wait_buf[..wait_len], &[(self.fence, bridge_v)]);
            self.summarize_submit_err(bridge_res)?;
            SUBMIT_TALLY.note(SubmitSource::Bridge);
            self.fence_value.store(bridge_v, Ordering::Release);
            self.gfx_submitted_value.store(bridge_v, Ordering::Release);
            self.gfx_waited_copy.store(pending_copy, Ordering::Release);
            *last_q = (Some(QueueKind::Graphics), false);
            cur = bridge_v;
        }
        let next = cur + 1;
        let wait = (cur > 0).then_some((self.fence, cur));
        self.summarize_submit_err(self.backend.queue_bind_sparse(queue, ops, wait, Some((self.fence, next))))?;
        SUBMIT_TALLY.note(SubmitSource::Sparse);
        self.fence_value.store(next, Ordering::Release);
        self.sparse_fence_value.store(next, Ordering::Release);
        *last_q = (Some(queue), true);
        Ok(next)
    }

    pub(crate) fn geometry_tiles_sent(&self) {
        let v = self.sparse_fence_value.load(Ordering::Acquire);
        self.tiles_sent.fetch_max(v, Ordering::Release);
    }

    pub(super) fn submit_cmd_async(&self, cmd: CmdListHandle) -> bool {
        if let Err(e) = self.backend.close_cmd_list(cmd) {
            tracing::warn!(error = %e, "host: async upload close failed");
            self.backend.destroy_cmd_list(cmd);
            return false;
        }
        STAGED_GFX.push(cmd);
        true
    }

    pub(super) fn retire_cmds_at(&self, v: u64, cmds: &[CmdListHandle]) {
        if cmds.is_empty() {
            return;
        }
        let mut retired = self.retired_cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
        retired.extend(cmds.iter().map(|&cmd| (v, cmd)));
    }

    pub(super) fn destroy_cmds(&self, cmds: &[CmdListHandle]) {
        for &cmd in cmds {
            self.backend.destroy_cmd_list(cmd);
        }
    }

    pub(super) fn submit_closed_async(&self, cmds: &[CmdListHandle]) -> BackendResult<u64> {
        if cmds.is_empty() {
            return Ok(0);
        }
        let v = self.submit_graphics_tagged(QueueKind::Graphics, cmds, false, false, SubmitSource::Staged)?;
        self.retire_cmds_at(v, cmds);
        Ok(v)
    }
}

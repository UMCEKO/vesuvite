#[allow(unused_imports)]
use super::*;

const ASYNC_PROBE_WINDOW: u64 = 600;

#[derive(Default)]
struct AsyncProbeQueue {
    submits: AtomicU64,
    lists: AtomicU64,
    exec_us: AtomicU64,
}

#[derive(Default)]
struct AsyncProbe {
    ticks: AtomicU64,
    queues: [AsyncProbeQueue; 2],
}

fn async_probe() -> &'static AsyncProbe {
    static PROBE: OnceLock<AsyncProbe> = OnceLock::new();
    PROBE.get_or_init(AsyncProbe::default)
}

fn async_probe_note(queue: usize, lists: usize, started: Instant) {
    let probe = async_probe();
    let slot = &probe.queues[usize::from(queue == crate::queues::COMPUTE)];
    slot.submits.fetch_add(1, Ordering::Relaxed);
    slot.lists.fetch_add(lists as u64, Ordering::Relaxed);
    slot.exec_us.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    let tick = probe.ticks.fetch_add(1, Ordering::Relaxed) + 1;
    if tick % ASYNC_PROBE_WINDOW != 0 {
        return;
    }
    let take = |q: &AsyncProbeQueue| {
        (
            q.submits.swap(0, Ordering::Relaxed),
            q.lists.swap(0, Ordering::Relaxed),
            q.exec_us.swap(0, Ordering::Relaxed),
        )
    };
    let (gfx_submits, gfx_lists, gfx_us) = take(&probe.queues[0]);
    let (cmp_submits, cmp_lists, cmp_us) = take(&probe.queues[1]);
    if cmp_submits > 0 {
        tracing::info!(
            window_submits = ASYNC_PROBE_WINDOW,
            gfx_submits,
            gfx_lists,
            gfx_exec_us = gfx_us,
            cmp_submits,
            cmp_lists,
            cmp_exec_us = cmp_us,
            "async-compute probe (host queue COMPUTE vs GRAPHICS, CPU execute time)"
        );
    } else {
        tracing::debug!(
            window_submits = ASYNC_PROBE_WINDOW,
            gfx_submits,
            gfx_lists,
            gfx_exec_us = gfx_us,
            cmp_submits = 0u64,
            "async-compute probe: no compute-queue lists in window"
        );
    }
}

pub(super) struct DiagBackSnap {
    pub(super) dst: usize,
    pub(super) present_seq: u64,
    pub(super) bytes: Vec<u8>,
}

const DIAG_BACK_SNAP_MAX: usize = 4096;

pub(super) fn diag_backs_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_DIAG_BACKS").is_ok_and(|v| v == "1"))
}

fn diag_backs_snaps() -> &'static Mutex<FastMap<u64, Vec<DiagBackSnap>>> {
    static SNAPS: OnceLock<Mutex<FastMap<u64, Vec<DiagBackSnap>>>> = OnceLock::new();
    SNAPS.get_or_init(|| Mutex::new(FastMap::default()))
}

pub(super) fn diag_backs_take(submission: u64) -> Vec<DiagBackSnap> {
    diag_backs_snaps().lock().unwrap_or_else(|e| e.into_inner()).remove(&submission).unwrap_or_default()
}

static FAILED_SUBMITS: AtomicU64 = AtomicU64::new(0);

pub(super) fn drain_failed_signals_and_gpu_writes<S>(
    signals: &mut Vec<(usize, u64)>,
    gpu_writes: &mut Vec<(S, usize, usize)>,
    mut on_signal: impl FnMut(usize, u64),
    mut on_copy_back_done: impl FnMut(&S, usize, usize),
) {
    for (fence, value) in std::mem::take(signals) {
        on_signal(fence, value);
    }
    for (sh, addr, len) in std::mem::take(gpu_writes) {
        on_copy_back_done(&sh, addr, len);
    }
}

pub(super) fn drain_failed_flight_state<FSignal, FCopyDone>(
    flight: &mut InFlightSubmit,
    on_signal: FSignal,
    on_copy_back_done: FCopyDone,
) where
    FSignal: FnMut(usize, u64),
    FCopyDone: FnMut(&Arc<crate::shadow::Shadow>, usize, usize),
{
    drain_failed_signals_and_gpu_writes(&mut flight.signals, &mut flight.gpu_writes, on_signal, on_copy_back_done);
    flight.writes.clear();
    flight.backs.clear();
    flight.texture_backs.clear();
    flight.readback_backs.clear();
}

fn pre_copy_dsts(lists: &[&HostList]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    for l in lists {
        let d = l.deferred.lock().unwrap_or_else(|e| e.into_inner());
        for step in &d.steps {
            if let LinuxStep::Copy(dst, _, len) = step {
                out.push((*dst as u64, dst.saturating_add(*len) as u64));
            }
        }
    }
    out
}

fn shadow_buffer_reads(lists: &[&HostList], reads: &mut Vec<war_diag::WarRange>) {
    let mut push = |buf: BufferId, lo: u64, hi: u64| {
        reads.push(war_diag::WarRange { space: WarSpace::Buffer(buf), lo, hi, kind: WarKind::MappedWrite });
    };
    for l in lists {
        let d = l.deferred.lock().unwrap_or_else(|e| e.into_inner());
        for sh in d.copies_held.values().filter(|sh| !sh.carded()) {
            push(sh.buffer, 0, sh.span().1);
        }
        for step in &d.steps {
            let (LinuxStep::Refresh(sh, addr, len, _) | LinuxStep::Exact(sh, addr, len, _)) = step else {
                continue;
            };
            if sh.carded() || d.copies_held.contains_key(&(Arc::as_ptr(sh) as usize)) {
                continue;
            }
            let (start, size) = sh.span();
            let at = |a: usize| (a as u64).saturating_sub(start).min(size);
            push(sh.buffer, at(*addr), at(addr.saturating_add(*len)));
        }
    }
}

fn copy_up_reads(
    reads: &mut Vec<war_diag::WarRange>,
    kind: WarKind,
    copies: impl Iterator<Item = (BufferId, u64, u64)>,
) {
    for (buf, lo, len) in copies {
        let space = WarSpace::Buffer(buf);
        reads.push(war_diag::WarRange { space, lo, hi: lo.saturating_add(len), kind });
    }
}

fn flight_title_reads(flight: &InFlightSubmit) -> Vec<war_diag::WarRange> {
    let mut reads = Vec::new();
    let mut push = |at: usize, len: usize, kind| {
        let (lo, hi) = (at as u64, at.saturating_add(len) as u64);
        reads.push(war_diag::WarRange { space: WarSpace::Title, lo, hi, kind });
    };
    for &(_, dst, [row, rows, pitch]) in &flight.backs {
        push(dst, backs_span(row, rows, pitch), WarKind::Back);
    }
    for &(at, _, n) in &flight.writes {
        push(at, n, WarKind::MappedWrite);
    }
    for (_, at, len) in &flight.gpu_writes {
        push(*at, *len, WarKind::GpuWrite);
    }
    reads
}

pub(super) fn release_lock_then_settle<T>(guard: std::sync::MutexGuard<'_, T>, settle: impl FnOnce()) {
    drop(guard);
    settle();
}

pub(super) fn scan_range_hazard(
    q: &InFlightQueue,
    owner: Option<usize>,
    from: usize,
    to: usize,
    acc: (u64, bool),
) -> (u64, bool) {
    let (mut need_fence, mut need_reaping) = acc;
    if from >= to {
        return acc;
    }
    let overlaps = |c: usize, d: usize| c < d && from < d && c < to;
    if q.reaping && !need_reaping {
        need_reaping = q.reaping_ranges.iter().any(|&(ro, ra, re)| owner != Some(ro) && overlaps(ra, re))
            || q.reaping_writes.iter().any(|&(at, _, n)| overlaps(at, at.saturating_add(n)));
    }
    for entry in &q.entries {
        if entry.fence_val <= need_fence {
            continue;
        }
        let hit = entry
            .gpu_writes
            .iter()
            .any(|(sh, a, len)| owner != Some(Arc::as_ptr(sh) as usize) && overlaps(*a, a.saturating_add(*len)))
            || entry
                .backs
                .iter()
                .any(|&(_, dst, [row, rows, pitch])| overlaps(dst, dst.saturating_add(backs_span(row, rows, pitch))))
            || entry.writes.iter().any(|&(at, _, n)| overlaps(at, at.saturating_add(n)));
        if hit {
            need_fence = need_fence.max(entry.fence_val);
        }
    }
    (need_fence, need_reaping)
}

impl Host {
    pub(super) fn settle_hazards_before_prepare(&self, lists: &[&HostList]) {
        let (mut wait_fence, mut wait_reaping) = {
            let q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            if q.entries.is_empty() && !q.reaping {
                return;
            }
            let latest_fence = q.entries.back().map(|e| e.fence_val).unwrap_or(0);
            let mut need = (0u64, false);
            for l in lists {
                let d = l.deferred.lock().unwrap_or_else(|e| e.into_inner());
                if !d.work.is_empty() {
                    need = (need.0.max(latest_fence), need.1 || q.reaping);
                    break;
                }
                for step in &d.steps {
                    match step {
                        LinuxStep::Copy(dst, src, len) => {
                            need = scan_range_hazard(&q, None, *src, src.saturating_add(*len), need);
                            need = scan_range_hazard(&q, None, *dst, dst.saturating_add(*len), need);
                        }
                        LinuxStep::Fill(_, src, len) => {
                            need = scan_range_hazard(&q, None, *src, src.saturating_add(*len), need);
                        }
                        LinuxStep::Refresh(sh, addr, len, _) | LinuxStep::Exact(sh, addr, len, _) => {
                            let owner = Some(Arc::as_ptr(sh) as usize);
                            need = scan_range_hazard(&q, owner, *addr, addr.saturating_add(*len), need);
                        }
                        LinuxStep::GpuWrite(..) => {}
                    }
                }
            }
            need
        };
        if wait_fence == 0 {
            let mut spans: FastMap<usize, (Arc<crate::shadow::Shadow>, usize, usize)> = FastMap::default();
            for l in lists {
                let d = l.deferred.lock().unwrap_or_else(|e| e.into_inner());
                for step in &d.steps {
                    let pair = match step {
                        LinuxStep::Refresh(sh, a, len, _) | LinuxStep::Exact(sh, a, len, _) => Some((sh, *a, *len)),
                        _ => None,
                    };
                    if let Some((sh, a, len)) = pair
                        && sh.writes_pending()
                    {
                        let end = a.saturating_add(len);
                        let key = Arc::as_ptr(sh) as usize;
                        spans
                            .entry(key)
                            .and_modify(|s| {
                                s.1 = s.1.min(a);
                                s.2 = s.2.max(end);
                            })
                            .or_insert_with(|| (sh.clone(), a, end));
                    }
                }
            }
            if !spans.is_empty() {
                let mut runs_left = 512usize;
                let stale = spans.values().any(|(sh, from, to)| sh.merge_under_writes(*from, to - from, &mut runs_left));
                if stale {
                    let q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                    wait_fence = q.entries.back().map(|e| e.fence_val).unwrap_or(0);
                    wait_reaping |= q.reaping;
                }
            }
        }
        if wait_fence > 0 {
            PROF_HAZARD_CNT.fetch_add(1, Ordering::Relaxed);
            let wt = Instant::now();
            self.wait_reaped(wait_fence);
            PROF_WAIT_HAZARD_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
        } else if wait_reaping {
            PROF_HAZARD_CNT.fetch_add(1, Ordering::Relaxed);
            let wt = Instant::now();
            drop(self.reap_lock.lock().unwrap_or_else(|e| e.into_inner()));
            PROF_WAIT_HAZARD_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if war_diag::war_on() {
            for (lo, hi) in pre_copy_dsts(lists) {
                war_diag::note_war_title_write(WarKind::PreCopy, lo, hi);
            }
        }
    }

    fn diag_backs_snapshot(&self, flight: &InFlightSubmit) {
        let present_seq = self.present_seq.load(Ordering::Acquire);
        let snaps: Vec<DiagBackSnap> = flight
            .backs
            .iter()
            .filter_map(|&(_, dst, [row, rows, pitch])| {
                let mut bytes = vec![0u8; backs_span(row, rows, pitch).min(DIAG_BACK_SNAP_MAX)];
                read_title(dst as *const u8, &mut bytes).then_some(DiagBackSnap { dst, present_seq, bytes })
            })
            .collect();
        if !snaps.is_empty() {
            diag_backs_snaps().lock().unwrap_or_else(|e| e.into_inner()).insert(flight.submission, snaps);
        }
    }

    pub(crate) fn execute(&self, lists: &[&HostList]) {
        if lists.is_empty() {
            return;
        }
        let t0 = Instant::now();
        self.execute_inner(ExecBatch::Borrowed(lists), 0);
        async_probe_note(crate::queues::GRAPHICS, lists.len(), t0);
    }

    pub(crate) fn execute_late(
        &self,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        queue: usize,
        after: [u64; 2],
    ) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        let n = order.len();
        let t0 = Instant::now();
        self.execute_inner(ExecBatch::Detached(lists, order), after[0].max(after[1]));
        async_probe_note(queue, n, t0);
    }

    fn stamp_card_fetch(&self, flight: &mut InFlightSubmit) {
        if let Some(cf) = flight.card_fetch.as_mut() {
            cf.fetched_after = self.card_send_submitted.load(Ordering::Acquire);
        }
    }

    fn finish_inline(&self, mut flight: InFlightSubmit, lists: &[&HostList]) {
        self.reap_in_flight();
        self.run_dump_targets(lists);
        let had_trailing = {
            let _guard = self.reap_lock.lock().unwrap_or_else(|e| e.into_inner());
            {
                let mut q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                q.reaping = true;
            }
            self.finish_entry_work(&mut flight);
            self.reaped_fence.fetch_max(flight.fence_val, Ordering::Release);
            FINISHED.fetch_max(flight.submission, Ordering::Release);
            if let Some(war) = war_diag::war() {
                war.retire_upto(flight.submission);
            }
            let had_trailing = drain_trailing_signals(&self.in_flight, |fence, value| {
                crate::fence::set(fence as crate::object::This, value);
            });
            drop(flight);
            self.sweep_retired();
            had_trailing
        };
        if had_trailing {
            poke_late_helper();
        }
    }

    fn fail_flight(
        &self,
        mut flight: InFlightSubmit,
        side: &mut SideSendBatch,
        copy_val: Option<u64>,
        gfx_settled: bool,
        err: &str,
    ) {
        let failed = FAILED_SUBMITS.fetch_add(1, Ordering::Relaxed) + 1;
        let abandoned_card_seq = side.card_seq.take();
        let abandoned_ring_reserve = side.card_ring_reserve.take().is_some();
        side.slab_copy_dsts.clear();
        tracing::error!(
            error = err,
            submission = flight.submission,
            fence = flight.fence_val,
            failed,
            abandoned_card_seq,
            abandoned_ring_reserve,
            removed = ?self.backend.device_removed_reason(),
            "host: submission failed; flight retired without landing"
        );
        if diag_backs_on() {
            diag_backs_take(flight.submission);
        }
        if let Some(war) = war_diag::war() {
            war.forget(flight.submission);
        }
        if let Some(cv) = copy_val {
            self.wait_copy_fence(cv);
        }
        let copy_done = copy_val.is_none_or(|cv| self.backend.fence_completed_value(self.copy_fence) >= cv);
        if let Some(cmd) = flight.copy_cmd.take() {
            if copy_done {
                self.backend.destroy_cmd_list(cmd);
            } else if let Some(cv) = copy_val {
                self.retired_copy_cmd_lists.lock().unwrap_or_else(|e| e.into_inner()).push_back((cv, cmd));
            }
        }
        let retire_at = (!gfx_settled && flight.fence_val > 0).then_some(flight.fence_val);
        for cmd in [flight.side_cmd.take(), flight.behind_cmd.take()].into_iter().flatten() {
            if let Some(v) = retire_at {
                self.retire_cmds_at(v, &[cmd]);
            } else {
                self.backend.destroy_cmd_list(cmd);
            }
        }
        self.discard_card_fetch(&mut flight, retire_at);
        let mut signals = Vec::new();
        drain_failed_flight_state(
            &mut flight,
            |fence, value| signals.push((fence, value)),
            |sh, addr, len| sh.copy_back_done(&[(addr, addr.saturating_add(len))]),
        );
        if gfx_settled {
            self.reap_in_flight();
        }
        let (unrouted, queue_empty): (Vec<(usize, u64)>, bool) = {
            let mut q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            let unrouted =
                signals.into_iter().filter(|&(fence, value)| !route_late_signal(&mut q, fence, value)).collect();
            (unrouted, q.entries.is_empty() && !q.reaping)
        };
        for &(fence, value) in &unrouted {
            crate::fence::set(fence as crate::object::This, value);
        }
        if gfx_settled && queue_empty {
            if flight.fence_val > 0 {
                self.reaped_fence.fetch_max(flight.fence_val, Ordering::Release);
            }
            FINISHED.fetch_max(flight.submission, Ordering::Release);
        }
        drop(flight);
        if !unrouted.is_empty() {
            poke_late_helper();
        }
    }

    fn settle_step(&self, v: u64, lists: &[&HostList], what: &str) -> Result<(), String> {
        let wt = Instant::now();
        let ok = self.wait_fence_lists(v, lists);
        PROF_WAIT_SYNC_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if ok { Ok(()) } else { Err(format!("{what} wait_fence {v} failed")) }
    }

    fn run_per_list(
        &self,
        flight: &mut InFlightSubmit,
        side: &mut SideSendBatch,
        lists: &[&HostList],
        after_fence: u64,
    ) -> Result<(), (String, bool)> {
        let mut after = after_fence;
        let mut submit = |flight: &mut InFlightSubmit, cmd: CmdListHandle, what: &str| -> Result<u64, (String, bool)> {
            let v = self
                .submit_as_after(QueueKind::Graphics, &[cmd], SubmitSource::Main, std::mem::take(&mut after))
                .map_err(|e| (format!("{what} submit failed: {e}"), true))?;
            flight.fence_val = flight.fence_val.max(v);
            Ok(v)
        };
        if let Some(scmd) = flight.side_cmd {
            let v = submit(flight, scmd, "side_cmd")?;
            self.commit_side_send(side, v);
            self.settle_step(v, &[], "side_cmd").map_err(|e| (e, false))?;
        }
        for (orig_idx, l) in lists.iter().enumerate() {
            let what = format!("per-list {orig_idx}");
            let v = submit(flight, l.list, &what)?;
            l.note_submitted(v);
            self.settle_step(v, &[*l], &what).map_err(|e| (e, false))?;
        }
        if let Some(b) = flight.behind_cmd {
            let v = submit(flight, b, "behind")?;
            self.settle_step(v, &[], "behind").map_err(|e| (e, false))?;
        }
        if let Some(fcmd) = flight.card_fetch.as_ref().map(|cf| cf.cmd) {
            self.stamp_card_fetch(flight);
            let v = submit(flight, fcmd, "card fetch")?;
            self.settle_step(v, &[], "card fetch").map_err(|e| (e, false))?;
        }
        Ok(())
    }

    pub(super) fn execute_inner(&self, batch: ExecBatch<'_>, after_fence: u64) {
        PROF_EXEC_CALLS.fetch_add(1, Ordering::Relaxed);
        let exec_guard = self.execute_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.try_reap_in_flight();
        while let Some(oldest) = self.oldest_in_flight_above(MAX_IN_FLIGHT) {
            if self.hang_latch.lost_latched() {
                break;
            }
            PROF_SYNC_OTHER.fetch_add(1, Ordering::Relaxed);
            let wt = Instant::now();
            if !self.wait_fence_raw(oldest) {
                break;
            }
            self.reap_in_flight();
            PROF_WAIT_SYNC_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let prep_t0 = Instant::now();
        let mut settle_after: Option<u64> = None;
        let pending_async: Option<InFlightSubmit> = {
            let detached_runs: Vec<&HostList>;
            let lists: &[&HostList] = match &batch {
                ExecBatch::Borrowed(s) => s,
                ExecBatch::Detached(d, order) => {
                    detached_runs = order.iter().map(|&i| d[i].host()).collect();
                    &detached_runs
                }
            };
            self.settle_hazards_before_prepare(lists);
            crate::shadow::let_go_idle();
            crate::descriptor::make_waiting();
            crate::slotfree::send();
            let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
            let prep_guard = war_diag::preparing(this_submission);
            let object_uploads = crate::texevents::take_objects();
            crate::shadow::preparing(this_submission);
            run_before_submit_batch(lists);
            crate::shadow::take_snapshots();
            let pieces_copies = crate::pieces::take();
            self.texture_send(this_submission);
            let mut seen_open: FastSet<usize> = FastSet::default();
            for l in lists {
                let used = l.take_open_uses();
                for object in used.iter().filter(|o| o.in_class()) {
                    if !seen_open.insert(Arc::as_ptr(object) as usize) {
                        continue;
                    }
                    crate::bufobj::lock_event(object);
                    if matches!(crate::shadow::object_written(object), crate::bufobj::Closed::Sent) {
                        crate::bufobj::sent_at_submission(object.len as u64);
                    }
                }
            }
            let small_owned = self.take_small_sends(this_submission);
            let (small_readback, small_copy_owned): (Vec<_>, Vec<_>) =
                small_owned.into_iter().partition(|send| send.copy.readback().is_some());
            let heap_sends = if crate::heapfeed::queued() {
                crate::heapfeed::take_for_send(this_submission)
            } else {
                None
            };
            crate::sparse::send(self);
            let war = war_diag::war();
            if let Some(war) = war {
                let mut reads = Vec::new();
                shadow_buffer_reads(lists, &mut reads);
                let small = small_copy_owned.iter().chain(&small_readback);
                copy_up_reads(&mut reads, WarKind::SmallSend, small.map(|s| (s.upload.id(), s.offset, s.len)));
                if let Some((queued, _)) = &heap_sends {
                    let heap = queued.iter().map(|q| (q.buffer.id(), q.offset, q.len));
                    copy_up_reads(&mut reads, WarKind::HeapFeed, heap);
                }
                war.record_reads(this_submission, self.present_seq.load(Ordering::Acquire), reads);
            }
            let mut copy_batch = self.record_and_submit_copy_queue(pieces_copies, small_copy_owned, heap_sends);
            let copy_val = copy_batch.fence_val;
            if vk_stats_on() {
                if copy_batch.copy_send_stats.0 > 0 {
                    COPY_STAT_COPY_SEND_CNT.fetch_add(copy_batch.copy_send_stats.0, Ordering::Relaxed);
                    COPY_STAT_COPY_SEND_BYTES.fetch_add(copy_batch.copy_send_stats.1, Ordering::Relaxed);
                }
                if copy_batch.small_send_stats.0 > 0 {
                    COPY_STAT_SMALL_SEND_CNT.fetch_add(copy_batch.small_send_stats.0, Ordering::Relaxed);
                    COPY_STAT_SMALL_SEND_BYTES.fetch_add(copy_batch.small_send_stats.1, Ordering::Relaxed);
                }
            }
            let mut side = self.record_side_sends(object_uploads, small_readback);
            if let Some(war) = war {
                let reads = std::mem::take(&mut side.war_reads);
                war.record_reads(this_submission, self.present_seq.load(Ordering::Acquire), reads);
            }
            for l in lists {
                l.layouts_submitted();
            }
            let mut moved = Vec::new();
            let behind = crate::copyback::behind(self, lists, this_submission, &mut moved);
            let mut flight = InFlightSubmit {
                submission: this_submission,
                copy_cmd: copy_batch.cmd.take(),
                side_cmd: side.cmd.take(),
                behind_cmd: behind,
                ..InFlightSubmit::default()
            };
            flight._held.append(&mut copy_batch.held);
            flight._held.append(&mut side.held);
            for l in lists {
                l.take_for_flight(&mut flight);
            }
            self.record_card_fetch(&mut flight);
            if let Some(war) = war {
                let present_seq = self.present_seq.load(Ordering::Acquire);
                war.record_reads(this_submission, present_seq, flight_title_reads(&flight));
            }
            if diag_backs_on() && !flight.backs.is_empty() {
                self.diag_backs_snapshot(&flight);
            }
            static SYNC_EACH_LIST: OnceLock<usize> = OnceLock::new();
            let sync_min = *SYNC_EACH_LIST.get_or_init(|| {
                std::env::var("LARP_SYNC_EACH_LIST")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(0)
            });
            let sync_each = sync_min > 0 && lists.len() >= sync_min;
            let has_backs = !flight.backs.is_empty();
            let has_mapped = flight
                .writes
                .iter()
                .any(|(_, w, _)| matches!(w, crate::queue::Written::Mapped(_)));
            let has_dump = crate::capture::dump_frame_active()
                || crate::capture::is_dumping_now()
                || (crate::capture::dump_frame().is_some() && lists.iter().any(|l| l.has_dump_or_probe()));
            let readback = needs_readback_settle(self.sync_config, has_backs, has_mapped);
            let settle = plan_settle(sync_each, sync_submit_on(), has_dump, readback);
            PROF_EXEC_PREP_NS.fetch_add(prep_t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            drop(prep_guard);
            if settle != SettleMode::Async {
                if has_backs {
                    PROF_SYNC_BACKS.fetch_add(1, Ordering::Relaxed);
                }
                if has_mapped {
                    PROF_SYNC_MAPPED.fetch_add(1, Ordering::Relaxed);
                }
                if has_dump {
                    PROF_SYNC_CAP.fetch_add(1, Ordering::Relaxed);
                }
                if !has_backs && !has_mapped && !has_dump {
                    PROF_SYNC_OTHER.fetch_add(1, Ordering::Relaxed);
                }
            }
            let staged = STAGED_GFX.take();
            let pre = plan_pre_batch(staged.len(), self.has_unwaited_copy(), settle == SettleMode::PerList);
            if pre == PreBatch::Separate
                && let Err(e) = self.submit_closed_async(&staged)
            {
                tracing::error!(error = %e, "host: staged submit failed");
                self.destroy_cmds(&staged);
            }
            if settle == SettleMode::PerList {
                match self.run_per_list(&mut flight, &mut side, lists, after_fence) {
                    Ok(()) => {
                        if let Some(war) = war {
                            war.set_fence(this_submission, flight.fence_val);
                        }
                        self.finish_inline(flight, lists);
                    }
                    Err((e, gfx_settled)) => self.fail_flight(flight, &mut side, copy_val, gfx_settled, &e),
                }
                None
            } else {
                let pre_slice: &[CmdListHandle] = if pre == PreBatch::Merge { &staged } else { &[] };
                let handles = compose_gfx_batch(
                    pre_slice,
                    flight.side_cmd,
                    lists.iter().map(|l| l.list),
                    flight.behind_cmd,
                    flight.card_fetch.as_ref().map(|cf| cf.cmd),
                );
                match self.submit_as_after(QueueKind::Graphics, &handles, SubmitSource::Main, after_fence) {
                    Ok(v) => {
                        if pre == PreBatch::Merge {
                            self.retire_cmds_at(v, &staged);
                        }
                        self.commit_side_send(&mut side, v);
                        self.stamp_card_fetch(&mut flight);
                        for l in lists {
                            l.note_submitted(v);
                        }
                        flight.fence_val = v;
                        if let Some(war) = war {
                            war.set_fence(this_submission, v);
                        }
                        match settle {
                            SettleMode::Async => Some(flight),
                            SettleMode::Reaped => {
                                settle_after = Some(v);
                                Some(flight)
                            }
                            SettleMode::Inline => {
                                match self.settle_step(v, lists, "inline") {
                                    Ok(()) => self.finish_inline(flight, lists),
                                    Err(e) => self.fail_flight(flight, &mut side, copy_val, false, &e),
                                }
                                None
                            }
                            SettleMode::PerList => unreachable!(),
                        }
                    }
                    Err(e) => {
                        if pre == PreBatch::Merge {
                            self.destroy_cmds(&staged);
                        }
                        self.fail_flight(flight, &mut side, copy_val, true, &format!("submit failed: {e}"));
                        None
                    }
                }
            }
        };
        match pending_async {
            Some(mut flight) => {
                if let ExecBatch::Detached(d, o) = batch {
                    flight.detached = Some((d, o));
                }
                {
                    let mut q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                    q.entries.push_back(flight);
                    self.in_flight_notify.notify_one();
                }
                start_reaper();
                debug_assert!(STAGED_GFX.is_empty());
                release_lock_then_settle(exec_guard, || {
                    if let Some(v) = settle_after {
                        let wt = Instant::now();
                        if !self.wait_reaped(v) {
                            tracing::error!(fence = v, "host: wait_reaped failed");
                        }
                        PROF_WAIT_SYNC_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                });
            }
            None => {
                debug_assert!(STAGED_GFX.is_empty());
                drop(exec_guard);
                if let ExecBatch::Detached(d, o) = batch {
                    crate::list::recycle(d, &o);
                }
            }
        }
    }
}

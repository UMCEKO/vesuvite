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

impl Host {
    pub(super) fn settle_hazards_before_prepare(&self, lists: &[&HostList]) {
        let (mut wait_fence, mut wait_reaping, active) = {
            let q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            if q.entries.is_empty() && !q.reaping {
                return;
            }
            let latest_fence = q.entries.back().map(|e| e.fence_val).unwrap_or(0);
            let mut need_fence = 0u64;
            let mut need_reaping = false;
            let overlaps = |a: usize, b: usize, c: usize, d: usize| a < d && c < b;
            let mut check_range = |owner: Option<usize>, from: usize, to: usize| {
                if from >= to {
                    return;
                }
                if q.reaping && !need_reaping {
                    for &(ro, ra, re) in &q.reaping_ranges {
                        if owner != Some(ro) && overlaps(from, to, ra, re) {
                            need_reaping = true;
                            break;
                        }
                    }
                    if !need_reaping {
                        for &(at, _, n) in &q.reaping_writes {
                            if overlaps(from, to, at, at.saturating_add(n)) {
                                need_reaping = true;
                                break;
                            }
                        }
                    }
                }
                for entry in q.entries.iter() {
                    if entry.fence_val <= need_fence {
                        continue;
                    }
                    let mut hit = false;
                    for (sh, a, len) in &entry.gpu_writes {
                        let ro = Arc::as_ptr(sh) as usize;
                        if owner != Some(ro) && overlaps(from, to, *a, a.saturating_add(*len)) {
                            hit = true;
                            break;
                        }
                    }
                    if !hit {
                        for &(_, dst, [_, rows, pitch]) in &entry.backs {
                            let len = rows.saturating_mul(pitch);
                            if overlaps(from, to, dst, dst.saturating_add(len)) {
                                hit = true;
                                break;
                            }
                        }
                    }
                    if !hit {
                        for &(at, _, n) in &entry.writes {
                            if overlaps(from, to, at, at.saturating_add(n)) {
                                hit = true;
                                break;
                            }
                        }
                    }
                    if hit {
                        need_fence = need_fence.max(entry.fence_val);
                    }
                }
            };
            for l in lists {
                let d = l.deferred.lock().unwrap_or_else(|e| e.into_inner());
                if !d.work.is_empty() {
                    need_fence = need_fence.max(latest_fence);
                    need_reaping |= q.reaping;
                    break;
                }
                for step in &d.steps {
                    match step {
                        LinuxStep::Copy(dst, src, len) => {
                            check_range(None, *src, src.saturating_add(*len));
                            check_range(None, *dst, dst.saturating_add(*len));
                        }
                        LinuxStep::Fill(_, src, len) => {
                            check_range(None, *src, src.saturating_add(*len));
                        }
                        LinuxStep::Refresh(sh, addr, len, _) | LinuxStep::Exact(sh, addr, len, _) => {
                            let owner = Arc::as_ptr(sh) as usize;
                            check_range(Some(owner), *addr, addr.saturating_add(*len));
                        }
                        LinuxStep::GpuWrite(..) => {}
                    }
                }
            }
            (need_fence, need_reaping, true)
        };
        if active && wait_fence == 0 {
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
    }

    pub(crate) fn execute(&self, lists: &[&HostList]) {
        if lists.is_empty() {
            return;
        }
        let t0 = Instant::now();
        self.execute_inner(ExecBatch::Borrowed(lists));
        async_probe_note(crate::queues::GRAPHICS, lists.len(), t0);
    }

    pub(crate) fn execute_late(
        &self,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        queue: usize,
        _after: [u64; 2],
    ) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        let n = order.len();
        let t0 = Instant::now();
        self.execute_inner(ExecBatch::Detached(lists, order));
        async_probe_note(queue, n, t0);
    }

    pub(super) fn execute_inner(&self, batch: ExecBatch<'_>) {
        PROF_EXEC_CALLS.fetch_add(1, Ordering::Relaxed);
        let exec_guard = self.execute_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.try_reap_in_flight();
        while let Some(oldest) = self.oldest_in_flight_above(MAX_IN_FLIGHT) {
            PROF_SYNC_OTHER.fetch_add(1, Ordering::Relaxed);
            let wt = Instant::now();
            self.wait_fence_raw(oldest);
            self.reap_in_flight();
            PROF_WAIT_SYNC_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let prep_t0 = Instant::now();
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
            let object_uploads = crate::texevents::take_objects();
            crate::shadow::preparing(this_submission);
            for l in lists {
                l.run_before_submit();
            }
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
            let sync_readback = (self.sync_config.settles_backs() && has_backs)
                || (self.sync_config.sync_mapped && has_mapped);
            let force_sync = sync_submit_on() || sync_each || has_dump || sync_readback;
            PROF_EXEC_PREP_NS.fetch_add(prep_t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if force_sync {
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
            if sync_each {
                let mut ok = true;
                let mut last_fence = 0u64;
                if let Some(scmd) = flight.side_cmd.take() {
                    match self.submit(QueueKind::Graphics, &[scmd]) {
                        Ok(v) => {
                            self.commit_side_send(&mut side, v);
                            last_fence = last_fence.max(v);
                            let wt = Instant::now();
                            let waited_ok = self.wait_fence_lists(v, &[]);
                            PROF_WAIT_SYNC_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            if !waited_ok {
                                tracing::error!(fence = v, "host: side_cmd wait_fence failed");
                                ok = false;
                            }
                        }
                        Err(e) => {
                            tracing::error!(error = %e, "host: side_cmd submit failed");
                            ok = false;
                        }
                    }
                    self.backend.destroy_cmd_list(scmd);
                }
                if ok {
                    for (orig_idx, l) in lists.iter().enumerate() {
                        match self.submit(QueueKind::Graphics, &[l.list]) {
                            Ok(v) => {
                                l.note_submitted(v);
                                last_fence = last_fence.max(v);
                                let wt = Instant::now();
                                let waited_ok = self.wait_fence_lists(v, &[*l]);
                                PROF_WAIT_SYNC_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                if !waited_ok {
                                    tracing::error!(fence = v, orig_idx, "host: per-list wait_fence failed");
                                    ok = false;
                                    break;
                                }
                            }
                            Err(e) => {
                                tracing::error!(error = %e, orig_idx, "host: per-list submit failed");
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if ok
                    && let Some(b) = behind
                {
                    match self.submit(QueueKind::Graphics, &[b]) {
                        Ok(v) => {
                            last_fence = last_fence.max(v);
                            let wt = Instant::now();
                            let waited_ok = self.wait_fence_lists(v, &[]);
                            PROF_WAIT_SYNC_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            if !waited_ok {
                                tracing::error!(fence = v, "host: behind wait_fence failed");
                                ok = false;
                            }
                        }
                        Err(e) => {
                            tracing::error!(error = %e, "host: behind submit failed");
                            ok = false;
                        }
                    }
                }
                if ok {
                    flight.fence_val = last_fence;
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
                        FINISHED.fetch_max(this_submission, Ordering::Release);
                        let mut had_trailing = false;
                        loop {
                            let trailing = {
                                let mut q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                                if q.reaping_signals.is_empty() {
                                    q.reaping = false;
                                    q.reaping_writes.clear();
                                    q.reaping_ranges.clear();
                                    break;
                                }
                                std::mem::take(&mut q.reaping_signals)
                            };
                            had_trailing = true;
                            for (fence, value) in trailing {
                                crate::fence::set(fence as crate::object::This, value);
                            }
                        }
                        drop(flight);
                        self.sweep_retired();
                        had_trailing
                    };
                    if had_trailing {
                        poke_late_helper();
                    }
                } else {
                    if let Some(cv) = copy_val {
                        self.wait_copy_fence(cv);
                    }
                    if let Some(c) = flight.copy_cmd.take() {
                        self.backend.destroy_cmd_list(c);
                    }
                    if let Some(b) = flight.behind_cmd.take() {
                        self.backend.destroy_cmd_list(b);
                    }
                }
                None
            } else {
                let mut handles = Vec::with_capacity(
                    lists.len() + usize::from(flight.side_cmd.is_some()) + usize::from(behind.is_some()),
                );
                if let Some(s) = flight.side_cmd {
                    handles.push(s);
                }
                handles.extend(lists.iter().map(|l| l.list));
                if let Some(b) = behind {
                    handles.push(b);
                }
                match self.submit(QueueKind::Graphics, &handles) {
                    Ok(v) => {
                        self.commit_side_send(&mut side, v);
                        for l in lists {
                            l.note_submitted(v);
                        }
                        flight.fence_val = v;
                        if force_sync {
                            let wt = Instant::now();
                            let ok = self.wait_fence_lists(v, lists);
                            PROF_WAIT_SYNC_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            if !ok {
                                tracing::error!(fence = v, "host: wait_fence failed");
                            }
                            if ok {
                                self.reap_in_flight();
                                self.run_dump_targets(lists);
                                let had_trailing = {
                                    let _guard = self.reap_lock.lock().unwrap_or_else(|e| e.into_inner());
                                    {
                                        let mut q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                                        q.reaping = true;
                                    }
                                    self.finish_entry_work(&mut flight);
                                    self.reaped_fence.fetch_max(v, Ordering::Release);
                                    FINISHED.fetch_max(this_submission, Ordering::Release);
                                    let mut had_trailing = false;
                                    loop {
                                        let trailing = {
                                            let mut q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                                            if q.reaping_signals.is_empty() {
                                                q.reaping = false;
                                                q.reaping_writes.clear();
                                                q.reaping_ranges.clear();
                                                break;
                                            }
                                            std::mem::take(&mut q.reaping_signals)
                                        };
                                        had_trailing = true;
                                        for (fence, value) in trailing {
                                            crate::fence::set(fence as crate::object::This, value);
                                        }
                                    }
                                    drop(flight);
                                    self.sweep_retired();
                                    had_trailing
                                };
                                if had_trailing {
                                    poke_late_helper();
                                }
                            } else {
                                if let Some(cv) = copy_val {
                                    self.wait_copy_fence(cv);
                                }
                                if let Some(c) = flight.copy_cmd.take() {
                                    self.backend.destroy_cmd_list(c);
                                }
                                if let Some(s) = flight.side_cmd.take() {
                                    self.backend.destroy_cmd_list(s);
                                }
                                if let Some(b) = flight.behind_cmd.take() {
                                    self.backend.destroy_cmd_list(b);
                                }
                            }
                            None
                        } else {
                            Some(flight)
                        }
                    }
                    Err(e) => {
                        tracing::error!(error = %e, "host: submit failed");
                        if let Some(cv) = copy_val {
                            self.wait_copy_fence(cv);
                        }
                        if let Some(c) = flight.copy_cmd.take() {
                            self.backend.destroy_cmd_list(c);
                        }
                        if let Some(s) = flight.side_cmd.take() {
                            self.backend.destroy_cmd_list(s);
                        }
                        if let Some(b) = flight.behind_cmd.take() {
                            self.backend.destroy_cmd_list(b);
                        }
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
                drop(exec_guard);
            }
            None => {
                drop(exec_guard);
                if let ExecBatch::Detached(d, o) = batch {
                    crate::list::recycle(d, &o);
                }
            }
        }
    }
}

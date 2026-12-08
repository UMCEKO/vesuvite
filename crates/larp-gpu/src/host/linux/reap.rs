#[allow(unused_imports)]
use super::*;

type Recycle = (Vec<crate::list::Detached>, Vec<usize>);

static FETCH_FAILED: AtomicU64 = AtomicU64::new(0);

pub(super) struct CardFetchPlan {
    pub(super) spans: Vec<CardFetchSpan>,
    pub(super) unspanned: Vec<(Arc<crate::shadow::Shadow>, usize, usize)>,
    pub(super) total_bytes: u64,
}

pub(super) struct PlacedCardSpan<T> {
    pub(super) item: T,
    pub(super) addr: usize,
    pub(super) len: usize,
    pub(super) from: usize,
    pub(super) n: usize,
    pub(super) off: u64,
}

pub(super) struct CardFetchLayout<T> {
    pub(super) spans: Vec<PlacedCardSpan<T>>,
    pub(super) unspanned: Vec<(T, usize, usize)>,
    pub(super) total_bytes: u64,
}

pub(super) fn plan_card_fetch_entries<T: Clone>(
    entries: &[(T, usize, usize)],
    is_carded: impl Fn(&T) -> bool,
    span_of: impl Fn(&T, usize, usize) -> Option<(usize, usize)>,
) -> CardFetchLayout<T> {
    let mut layout = CardFetchLayout { spans: Vec::new(), unspanned: Vec::new(), total_bytes: 0 };
    for (item, addr, len) in entries.iter().filter(|(item, _, _)| is_carded(item)) {
        if let Some((from, to)) = span_of(item, *addr, addr.saturating_add(*len))
            && to > from
        {
            let n = to - from;
            layout.spans.push(PlacedCardSpan { item: item.clone(), addr: *addr, len: *len, from, n, off: layout.total_bytes });
            layout.total_bytes += n as u64;
        } else {
            layout.unspanned.push((item.clone(), *addr, *len));
        }
    }
    layout
}

pub(super) fn plan_card_fetch(gpu_writes: &[(Arc<crate::shadow::Shadow>, usize, usize)]) -> CardFetchPlan {
    let layout = plan_card_fetch_entries(
        gpu_writes,
        |sh| sh.carded(),
        |sh, addr, end| sh.card_span(addr, end).map(|span| (span.from as usize, span.to as usize)),
    );
    CardFetchPlan {
        spans: layout
            .spans
            .into_iter()
            .map(|p| CardFetchSpan { shadow: p.item, addr: p.addr, len: p.len, from: p.from, n: p.n, off: p.off })
            .collect(),
        unspanned: layout.unspanned,
        total_bytes: layout.total_bytes,
    }
}

pub(super) fn drain_ready(q: &mut InFlightQueue, done: u64) -> (Vec<InFlightSubmit>, Vec<(usize, u64)>) {
    let mut out = Vec::new();
    while q.entries.front().is_some_and(|e| e.fence_val <= done) {
        if let Some(entry) = q.entries.pop_front() {
            out.push(entry);
        }
    }
    if out.is_empty() {
        let stray = if !q.reaping && !q.reaping_signals.is_empty() {
            std::mem::take(&mut q.reaping_signals)
        } else {
            Vec::new()
        };
        return (out, stray);
    }
    q.reaping = true;
    q.reaping_writes.clear();
    q.reaping_ranges.clear();
    for e in &out {
        q.reaping_writes.extend_from_slice(&e.writes);
        for (sh, a, len) in &e.gpu_writes {
            q.reaping_ranges.push((Arc::as_ptr(sh) as usize, *a, a.saturating_add(*len)));
        }
        for &(_, dst, [row, rows, pitch]) in &e.backs {
            q.reaping_ranges.push((0, dst, dst.saturating_add(backs_span(row, rows, pitch))));
        }
    }
    (out, Vec::new())
}

pub(super) fn drain_trailing_signals(in_flight: &Mutex<InFlightQueue>, mut set: impl FnMut(usize, u64)) -> bool {
    let mut had_trailing = false;
    loop {
        let trailing = {
            let mut q = in_flight.lock().unwrap_or_else(|e| e.into_inner());
            if q.reaping_signals.is_empty() {
                q.reaping = false;
                q.reaping_writes.clear();
                q.reaping_ranges.clear();
                return had_trailing;
            }
            std::mem::take(&mut q.reaping_signals)
        };
        had_trailing = true;
        for (fence, value) in trailing {
            set(fence, value);
        }
    }
}

pub(super) fn retire_ready(
    in_flight: &Mutex<InFlightQueue>,
    ready: Vec<InFlightSubmit>,
    mut finish: impl FnMut(&mut InFlightSubmit),
    mut set: impl FnMut(usize, u64),
    mut retired: impl FnMut(u64, u64),
) -> (Vec<Recycle>, bool) {
    let mut recycles = Vec::new();
    let mut should_poke = false;
    for mut entry in ready {
        let had_writes = !entry.writes.is_empty();
        finish(&mut entry);
        let signals = std::mem::take(&mut entry.signals);
        if !signals.is_empty() || had_writes {
            should_poke = true;
        }
        for (fence, value) in signals {
            set(fence, value);
        }
        retired(entry.fence_val, entry.submission);
        if let Some(detached) = entry.detached.take() {
            recycles.push(detached);
        }
    }
    should_poke |= drain_trailing_signals(in_flight, set);
    (recycles, should_poke)
}

pub(super) fn land_back_rows<F: FnMut(usize, usize, usize)>(dst: usize, layout: [usize; 3], mut copy_row: F) -> usize {
    let [row, rows, pitch] = layout;
    let span = backs_span(row, rows, pitch);
    if span == 0 {
        return 0;
    }
    let src_pitch = row.saturating_add(255) & !255;
    for r in 0..rows {
        copy_row(
            r.saturating_mul(src_pitch),
            dst.saturating_add(r.saturating_mul(pitch)),
            row,
        );
    }
    span
}

fn set_fence(fence: usize, value: u64) {
    crate::fence::set(fence as crate::object::This, value);
}

impl Host {
    pub(crate) fn sweep_retired(&self) {
        let done = self.completed_fence_value();
        let copy_done = self.backend.fence_completed_value(self.copy_fence);
        let cur_pf = self.present_seq.load(Ordering::Acquire);
        {
            let mut cmds = self.retired_cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
            while cmds.front().is_some_and(|&(v, _)| v <= done) {
                if let Some((_, cmd)) = cmds.pop_front() {
                    self.backend.destroy_cmd_list(cmd);
                }
            }
        }
        {
            let mut copy_cmds = self.retired_copy_cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
            while copy_cmds.front().is_some_and(|&(v, _)| v <= copy_done) {
                if let Some((_, cmd)) = copy_cmds.pop_front() {
                    self.backend.destroy_cmd_list(cmd);
                }
            }
        }
        {
            let mut pipes = self.retired_pipelines.lock().unwrap_or_else(|e| e.into_inner());
            while pipes.front().is_some_and(|&(v, pf, _)| v <= done && pf <= cur_pf) {
                if let Some((_, _, id)) = pipes.pop_front() {
                    self.backend.destroy_pipeline(id);
                }
            }
        }
        {
            let mut accels = self.retired_accel_structs.lock().unwrap_or_else(|e| e.into_inner());
            while accels.front().is_some_and(|&(v, pf, _)| v <= done && pf <= cur_pf) {
                if let Some((_, _, handle)) = accels.pop_front() {
                    self.backend.destroy_accel_struct(handle);
                }
            }
        }
        {
            let mut bufs = self.retired_buffers.lock().unwrap_or_else(|e| e.into_inner());
            while bufs.front().is_some_and(|&(v, copy_v, pf, _)| {
                can_sweep_retired(v, copy_v, done, copy_done) && pf <= cur_pf
            }) {
                if let Some((_, _, _, id)) = bufs.pop_front() {
                    self.backend.destroy_buffer(id);
                }
            }
        }
        {
            let mut imgs = self.retired_images.lock().unwrap_or_else(|e| e.into_inner());
            while imgs.front().is_some_and(|&(v, pf, _)| v <= done && pf <= cur_pf) {
                if let Some((_, _, id)) = imgs.pop_front() {
                    self.backend.destroy_image(id);
                }
            }
        }
        {
            let mut heaps = self.retired_heaps.lock().unwrap_or_else(|e| e.into_inner());
            while heaps.front().is_some_and(|&(v, copy_v, pf, _)| {
                can_sweep_retired(v, copy_v, done, copy_done) && pf <= cur_pf
            }) {
                if let Some((_, _, _, id)) = heaps.pop_front() {
                    self.backend.destroy_heap(id);
                }
            }
        }
        let expired: Vec<Retired> = {
            let mut objs = self.retired_objects.lock().unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::new();
            while objs
                .front()
                .is_some_and(|&(v, copy_v, _)| can_sweep_retired(v, copy_v, done, copy_done))
            {
                if let Some((_, _, obj)) = objs.pop_front() {
                    out.push(obj);
                }
            }
            out
        };
        drop(expired);
    }

    pub(crate) fn completed_fence_value(&self) -> u64 {
        self.backend.fence_completed_value(self.fence)
    }

    pub(crate) fn wait_fence(&self, value: u64) -> bool {
        self.wait_fence_lists(value, &[])
    }

    pub(super) fn wait_fence_raw(&self, value: u64) -> bool {
        self.wait_fence_lists(value, &[])
    }

    pub(crate) fn wait_idle(&self) {
        PROF_WAIT_IDLE_CNT.fetch_add(1, Ordering::Relaxed);
        let wt = Instant::now();
        let cv = self.copy_fence_value.load(Ordering::Acquire);
        if cv > 0 {
            self.wait_copy_fence(cv);
        }
        let v = self.fence_value.load(Ordering::Acquire);
        if v > 0 {
            self.wait_fence_raw(v);
        }
        self.reap_in_flight();
        PROF_WAIT_IDLE_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    pub(super) fn wait_reaped(&self, value: u64) -> bool {
        if value == 0 || self.reaped_fence.load(Ordering::Acquire) >= value {
            return true;
        }
        let ok = self.wait_fence_raw(value);
        self.reap_in_flight();
        ok
    }

    pub(crate) fn reap_in_flight(&self) {
        let (recycles, should_poke) = {
            let guard = self.reap_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.reap_locked(&guard)
        };
        for (d, o) in recycles {
            crate::list::recycle(d, &o);
        }
        if should_poke {
            poke_late_helper();
        }
    }

    pub(super) fn try_reap_in_flight(&self) {
        let result = if let Ok(guard) = self.reap_lock.try_lock() {
            Some(self.reap_locked(&guard))
        } else {
            None
        };
        if let Some((recycles, should_poke)) = result {
            for (d, o) in recycles {
                crate::list::recycle(d, &o);
            }
            if should_poke {
                poke_late_helper();
            }
        }
    }

    pub(super) fn oldest_in_flight_above(&self, limit: usize) -> Option<u64> {
        let q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        if q.entries.len() >= limit {
            q.entries.front().map(|e| e.fence_val)
        } else {
            None
        }
    }

    pub(super) fn reap_locked(&self, _reap_guard: &std::sync::MutexGuard<'_, ()>) -> (Vec<Recycle>, bool) {
        let done = self.completed_fence_value();
        let (ready, stray_signals) = {
            let mut q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            drain_ready(&mut q, done)
        };
        let mut recycles = Vec::new();
        let mut should_poke = false;
        if !ready.is_empty() {
            (recycles, should_poke) = retire_ready(
                &self.in_flight,
                ready,
                |entry| self.finish_entry_work(entry),
                set_fence,
                |fence_val, submission| {
                    self.reaped_fence.fetch_max(fence_val, Ordering::Release);
                    FINISHED.fetch_max(submission, Ordering::Release);
                    if let Some(war) = super::war_diag::war() {
                        war.retire_upto(submission);
                    }
                },
            );
        } else if !stray_signals.is_empty() {
            should_poke = true;
            for (fence, value) in stray_signals {
                set_fence(fence, value);
            }
        }
        self.sweep_retired();
        (recycles, should_poke)
    }

    fn diag_backs_landing(&self, snap: DiagBackSnap, submission: u64, span: usize) {
        let mut now = vec![0u8; snap.bytes.len()];
        let readable = read_title(snap.dst as *const u8, &mut now);
        let title_changed = readable && now != snap.bytes;
        let frame_lag = self.present_seq.load(Ordering::Acquire).saturating_sub(snap.present_seq);
        tracing::info!(
            submission,
            dst = snap.dst,
            span,
            snap_bytes = snap.bytes.len(),
            readable,
            title_changed,
            shadowed = crate::shadow::find(snap.dst as u64, span as u64).is_some(),
            heapfed = crate::heapfeed::holds(snap.dst as u64, span as u64),
            region_owned = crate::regions::owned(snap.dst, span),
            frame_lag,
            "diag-backs: landing"
        );
    }

    pub(super) fn record_card_fetch(&self, flight: &mut InFlightSubmit) {
        flight.card_fetch = None;
        let plan = plan_card_fetch(&flight.gpu_writes);
        if plan.spans.is_empty() {
            return;
        }
        let total = plan.total_bytes;
        let Some(rb) = self.read_back_buffer(MemoryPool::Upload, total) else {
            FETCH_FAILED.fetch_add(1, Ordering::Relaxed);
            tracing::error!(
                submission = flight.submission,
                total,
                spans = plan.spans.len(),
                "card fetch: readback buffer allocation failed"
            );
            return;
        };
        let cmd = match self.backend.create_cmd_list(QueueKind::Graphics, true) {
            Ok(cmd) => cmd,
            Err(e) => {
                FETCH_FAILED.fetch_add(1, Ordering::Relaxed);
                tracing::error!(
                    submission = flight.submission,
                    total,
                    error = ?e,
                    "card fetch: command list creation failed"
                );
                self.backend.destroy_buffer(rb);
                return;
            }
        };
        crate::barriers::wait_cmd(cmd, crate::barriers::Wait::CopyBefore);
        let mut batcher = CopyRegionBatcher::new();
        let mut emit = |dst, src, regions: &[CopyBufferRegion]| {
            self.backend.cmd_copy_buffer_regions(cmd, dst, src, regions);
        };
        for s in &plan.spans {
            batcher.push(
                rb,
                s.shadow.buffer,
                CopyBufferRegion { dst_offset: s.off, src_offset: s.from as u64, size: s.n as u64 },
                &mut emit,
            );
        }
        batcher.flush(&mut emit);
        if let Err(e) = self.backend.close_cmd_list(cmd) {
            FETCH_FAILED.fetch_add(1, Ordering::Relaxed);
            tracing::error!(
                submission = flight.submission,
                total,
                error = ?e,
                "card fetch: command list close failed"
            );
            self.backend.destroy_cmd_list(cmd);
            self.backend.destroy_buffer(rb);
            return;
        }
        if vk_stats_on() {
            COPY_STAT_CARD_FETCH_CNT.fetch_add(plan.spans.len() as u64, Ordering::Relaxed);
            COPY_STAT_CARD_FETCH_BYTES.fetch_add(total, Ordering::Relaxed);
        }
        flight.card_fetch =
            Some(CardFetch { cmd, rb, spans: plan.spans, unspanned: plan.unspanned, fetched_after: 0 });
    }

    pub(super) fn discard_card_fetch(&self, flight: &mut InFlightSubmit, retire_at: Option<u64>) {
        if let Some(cf) = flight.card_fetch.take() {
            if let Some(v) = retire_at {
                self.retire_cmds_at(v, &[cf.cmd]);
            } else {
                self.backend.destroy_cmd_list(cf.cmd);
            }
            self.retire_buffer(cf.rb);
        }
    }

    fn land_card_fetch(&self, cf: CardFetch) {
        if let Some(ptr) = self.backend.buffer_mapped_ptr(cf.rb) {
            let mut title = Vec::new();
            for s in &cf.spans {
                // SAFETY: rb is mapped for the plan's total bytes and the flight's fence has completed.
                let gpu = unsafe { std::slice::from_raw_parts(ptr.add(s.off as usize), s.n) };
                s.shadow.card_merge_relay(s.from, gpu, cf.fetched_after, &mut title);
                s.shadow.copy_back_done(&[(s.addr, s.addr.saturating_add(s.len))]);
            }
        } else {
            FETCH_FAILED.fetch_add(1, Ordering::Relaxed);
            tracing::error!(rb = ?cf.rb, spans = cf.spans.len(), "card fetch: readback buffer not mapped");
            for s in &cf.spans {
                s.shadow.copy_back_done(&[(s.addr, s.addr.saturating_add(s.len))]);
            }
        }
        for (sh, addr, len) in &cf.unspanned {
            sh.copy_back_done(&[(*addr, addr.saturating_add(*len))]);
        }
        crate::shadow::relay_fetched(cf.fetched_after);
        self.backend.destroy_cmd_list(cf.cmd);
        self.retire_buffer(cf.rb);
    }

    pub(super) fn finish_entry_work(&self, entry: &mut InFlightSubmit) {
        if let Some(c) = entry.copy_cmd.take() {
            self.backend.destroy_cmd_list(c);
        }
        if let Some(s) = entry.side_cmd.take() {
            self.backend.destroy_cmd_list(s);
        }
        if let Some(b) = entry.behind_cmd.take() {
            self.backend.destroy_cmd_list(b);
        }
        let gpu_writes = std::mem::take(&mut entry.gpu_writes);
        let backs = std::mem::take(&mut entry.backs);
        let writes = std::mem::take(&mut entry.writes);
        let texture_backs = std::mem::take(&mut entry.texture_backs);
        let readback_backs = std::mem::take(&mut entry.readback_backs);
        let (carded, non_carded): (Vec<_>, Vec<_>) =
            gpu_writes.into_iter().partition(|(sh, _, _)| sh.carded());
        if !non_carded.is_empty() {
            let work: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> =
                non_carded.iter().map(|(sh, a, l)| (sh.clone(), *a, a.saturating_add(*l))).collect();
            for (sh, from, to) in &work {
                sh.relay_compared(*from, to - from);
            }
            let found = crate::shadow::find_all(&work);
            let (mut now, mut title) = (Vec::new(), Vec::new());
            for ((sh, from, to), f) in work.iter().zip(found) {
                for (at, n) in f {
                    sh.relay_merge(at, n, &mut now, &mut title);
                }
                sh.copy_back_done(&[(*from, *to)]);
            }
        }
        if let Some(cf) = entry.card_fetch.take() {
            self.land_card_fetch(cf);
        } else {
            for (sh, addr, len) in &carded {
                sh.copy_back_done(&[(*addr, addr.saturating_add(*len))]);
            }
        }
        if vk_stats_on() {
            let mut rb_cnt = 0u64;
            let mut rb_bytes = 0u64;
            for (_, _, [row, rows, _]) in &backs {
                rb_cnt += 1;
                rb_bytes = rb_bytes.saturating_add(row.saturating_mul(*rows) as u64);
            }
            if !readback_backs.is_empty() {
                let mut spans: FastMap<usize, (usize, usize)> = FastMap::default();
                for list_rbs in &entry._readbacks {
                    for writes in list_rbs {
                        let Some(rb) = writes.shadow.readback() else { continue };
                        let rb_end = rb.start.saturating_add(rb.len);
                        let key = Arc::as_ptr(rb) as usize;
                        for &(a, b) in &writes.ranges {
                            let from = a.max(rb.start) - rb.start;
                            let to = b.min(rb_end).saturating_sub(rb.start);
                            if from >= to {
                                continue;
                            }
                            spans
                                .entry(key)
                                .and_modify(|s| {
                                    s.0 = s.0.min(from);
                                    s.1 = s.1.max(to);
                                })
                                .or_insert((from, to));
                        }
                    }
                }
                for &(from, to) in spans.values() {
                    rb_cnt += 1;
                    rb_bytes = rb_bytes.saturating_add((to - from) as u64);
                }
            }
            if rb_cnt > 0 {
                COPY_STAT_READBACK_CNT.fetch_add(rb_cnt, Ordering::Relaxed);
                COPY_STAT_READBACK_BYTES.fetch_add(rb_bytes, Ordering::Relaxed);
            }
        }
        let mut snaps = if diag_backs_on() { diag_backs_take(entry.submission) } else { Vec::new() };
        for (buf, dst, layout) in backs {
            let span = backs_span(layout[0], layout[1], layout[2]);
            if span == 0 {
                continue;
            }
            let Some(src) = self.backend.buffer_mapped_ptr(buf.id()) else {
                continue;
            };
            if let Some(i) = snaps.iter().position(|s| s.dst == dst) {
                self.diag_backs_landing(snaps.swap_remove(i), entry.submission, span);
            }
            crate::watch::our_write(dst, span, || {
                land_back_rows(dst, layout, |src_off, dst_addr, len| {
                    // SAFETY: the readback buffer is mapped and holds `rows` rows at the 256-byte pitch.
                    write_mapped(dst_addr as *mut u8, unsafe { src.add(src_off) }, len);
                });
            });
        }
        for (dst, what, bytes) in writes {
            what.write(dst as *mut u8, bytes);
        }
        if !texture_backs.is_empty() {
            crate::copyback::ran(texture_backs);
        }
        if !readback_backs.is_empty() {
            crate::copyback::readbacks::land(readback_backs);
        }
    }
}

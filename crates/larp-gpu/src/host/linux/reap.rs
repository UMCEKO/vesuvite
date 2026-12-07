#[allow(unused_imports)]
use super::*;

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

    pub(super) fn reap_locked(
        &self,
        _reap_guard: &std::sync::MutexGuard<'_, ()>,
    ) -> (Vec<(Vec<crate::list::Detached>, Vec<usize>)>, bool) {
        let done = self.completed_fence_value();
        let (ready, stray_signals) = {
            let mut q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::new();
            while q.entries.front().is_some_and(|e| e.fence_val <= done) {
                if let Some(entry) = q.entries.pop_front() {
                    out.push(entry);
                }
            }
            if !out.is_empty() {
                q.reaping = true;
                q.reaping_writes.clear();
                q.reaping_ranges.clear();
                for e in &out {
                    q.reaping_writes.extend_from_slice(&e.writes);
                    for (sh, a, len) in &e.gpu_writes {
                        q.reaping_ranges.push((Arc::as_ptr(sh) as usize, *a, a.saturating_add(*len)));
                    }
                    for &(_, dst, [_, rows, pitch]) in &e.backs {
                        let len = rows.saturating_mul(pitch);
                        q.reaping_ranges.push((0, dst, dst.saturating_add(len)));
                    }
                }
                (out, Vec::new())
            } else {
                let stray = if !q.reaping && !q.reaping_signals.is_empty() {
                    std::mem::take(&mut q.reaping_signals)
                } else {
                    Vec::new()
                };
                (out, stray)
            }
        };
        let mut recycles = Vec::new();
        let mut should_poke = false;
        if !ready.is_empty() {
            for mut entry in ready {
                let had_writes = !entry.writes.is_empty();
                self.finish_entry_work(&mut entry);
                let signals = std::mem::take(&mut entry.signals);
                if !signals.is_empty() || had_writes {
                    should_poke = true;
                }
                for (fence, value) in signals {
                    crate::fence::set(fence as crate::object::This, value);
                }
                self.reaped_fence.fetch_max(entry.fence_val, Ordering::Release);
                FINISHED.fetch_max(entry.submission, Ordering::Release);
                if let Some(detached) = entry.detached.take() {
                    recycles.push(detached);
                }
                drop(entry);
            }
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
                should_poke = true;
                for (fence, value) in trailing {
                    crate::fence::set(fence as crate::object::This, value);
                }
            }
        } else if !stray_signals.is_empty() {
            should_poke = true;
            for (fence, value) in stray_signals {
                crate::fence::set(fence as crate::object::This, value);
            }
        }
        self.sweep_retired();
        (recycles, should_poke)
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
        if !carded.is_empty() {
            let mut total = 0u64;
            let mut spans = Vec::with_capacity(carded.len());
            for (sh, addr, len) in &carded {
                if let Some(span) = sh.card_span(*addr, addr.saturating_add(*len))
                    && span.to > span.from
                {
                    let n = (span.to - span.from) as u64;
                    spans.push((sh.clone(), *addr, *len, span.from as usize, n as usize, total));
                    total += n;
                } else {
                    sh.copy_back_done(&[(*addr, addr.saturating_add(*len))]);
                }
            }
            if total > 0
                && let Some(rb) = self.read_back_buffer(MemoryPool::Upload, total)
            {
                if let Ok(cmd) = self.backend.create_cmd_list(QueueKind::Graphics, true) {
                    let mut batcher = CopyRegionBatcher::new();
                    let mut emit = |dst, src, regions: &[CopyBufferRegion]| {
                        self.backend.cmd_copy_buffer_regions(cmd, dst, src, regions);
                    };
                    for (sh, _, _, from, n, off) in &spans {
                        batcher.push(
                            rb,
                            sh.buffer,
                            CopyBufferRegion { dst_offset: *off, src_offset: *from as u64, size: *n as u64 },
                            &mut emit,
                        );
                    }
                    batcher.flush(&mut emit);
                    if vk_stats_on() {
                        COPY_STAT_CARD_FETCH_CNT.fetch_add(spans.len() as u64, Ordering::Relaxed);
                        COPY_STAT_CARD_FETCH_BYTES.fetch_add(total, Ordering::Relaxed);
                    }
                    let fetched_after = self.card_send_submitted.load(Ordering::Acquire);
                    self.submit_and_wait_cmd(cmd);
                    if let Some(ptr) = self.backend.buffer_mapped_ptr(rb) {
                        let mut title = Vec::new();
                        for (sh, addr, len, from, n, off) in &spans {
                            // SAFETY: readback buffer is mapped for `total` bytes and GPU copy finished.
                            let gpu = unsafe { std::slice::from_raw_parts(ptr.add(*off as usize), *n) };
                            sh.card_merge_relay(*from, gpu, fetched_after, &mut title);
                            sh.copy_back_done(&[(*addr, addr.saturating_add(*len))]);
                        }
                    } else {
                        for (sh, addr, len, _, _, _) in &spans {
                            sh.copy_back_done(&[(*addr, addr.saturating_add(*len))]);
                        }
                    }
                    crate::shadow::relay_fetched(fetched_after);
                } else {
                    for (sh, addr, len, _, _, _) in &spans {
                        sh.copy_back_done(&[(*addr, addr.saturating_add(*len))]);
                    }
                }
                self.retire_buffer(rb);
            } else {
                for (sh, addr, len, _, _, _) in &spans {
                    sh.copy_back_done(&[(*addr, addr.saturating_add(*len))]);
                }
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
        for (buf, dst, [row, rows, pitch]) in backs {
            if let Some(src) = self.backend.buffer_mapped_ptr(buf.id()) {
                let src_pitch = (row + 255) & !255;
                for r in 0..rows {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.add(r * src_pitch),
                            (dst as *mut u8).add(r * pitch),
                            row,
                        );
                    }
                }
            }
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

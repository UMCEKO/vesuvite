#[allow(unused_imports)]
use super::*;

pub(super) fn compute_drain_target(
    frame_latency: u32,
    capture_this_frame: bool,
    submitted_val: Option<u64>,
    ring_fences: [u64; 3],
    cur_ring: usize,
) -> Option<u64> {
    if capture_this_frame || frame_latency == 0 {
        return submitted_val;
    }
    let behind = if frame_latency == 1 { 2 } else { 1 };
    let prev = ring_fences[(cur_ring + behind) % 3];
    (prev > 0).then_some(prev)
}

impl Host {
    pub(super) fn run_dump_targets(&self, lists: &[&HostList]) {
        let Some(target_frame) = crate::capture::dump_frame() else {
            return;
        };
        let mut seen = std::collections::BTreeSet::new();
        let mut targets = Vec::new();
        for l in lists {
            for t in l.take_dump_targets() {
                if targets.len() < 256 && seen.insert(t.0) {
                    targets.push(t);
                }
            }
        }
        if !targets.is_empty() {
            static DUMP_SEQ: AtomicU64 = AtomicU64::new(0);
            let dir = crate::capture::dump_dir(target_frame);
            let _ = std::fs::create_dir_all(&dir);
            for (img, w, h, fmt, label) in targets {
                if crate::capture::format_bpp(fmt).is_none() {
                    continue;
                }
                let idx = DUMP_SEQ.fetch_add(1, Ordering::Relaxed);
                if idx >= 256 {
                    break;
                }
                let path = dir.join(format!("rt-{idx:02}-img{}-{w}x{h}.png", img.index()));
                crate::capture::capture_image_to_path(self, img, w, h, fmt, &label, &path);
            }
        }
        let mut probe_targets = Vec::new();
        let mut probe_buffers = Vec::new();
        for l in lists {
            probe_targets.extend(l.take_probe_targets());
            probe_buffers.extend(l.take_probe_buffers());
        }
        if !probe_targets.is_empty() {
            let dir = crate::capture::dump_dir(target_frame);
            let _ = std::fs::create_dir_all(&dir);
            for (img, w, h, fmt, label) in probe_targets {
                let path = dir.join(format!("{label}.png"));
                crate::capture::capture_image_to_path(self, img, w, h, fmt, &label, &path);
            }
        }
        for (label, addr, size, gpu_src, cpu_bytes) in probe_buffers {
            crate::capture::capture_buffer_probe(self, &label, addr, size, gpu_src, &cpu_bytes);
        }
    }

    pub(crate) fn present_image(&self, image: ImageId, width: u32, height: u32, format: DxgiFormat, frame: u64) -> bool {
        let Some(fmt) = swap_format(format) else {
            tracing::warn!(format = format.0, "present: unsupported format");
            return false;
        };
        self.present_planes(image, width.max(1), height.max(1), fmt, &[], &[], frame)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn present_planes(
        &self,
        image: ImageId,
        width: u32,
        height: u32,
        format: DxgiFormat,
        over: &[(ImageId, DxgiFormat)],
        held_planes: &[Arc<crate::resource::HostTexture>],
        frame: u64,
    ) -> bool {
        use larp_gpu_abi::{BarrierAccess, BarrierLayout, BarrierSync, TextureBarrier};
        let rt = Instant::now();
        self.try_reap_in_flight();
        PROF_WAIT_REAP_NS.fetch_add(rt.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let sc = {
            let mut guard = self.swapchain.lock().unwrap_or_else(|e| e.into_inner());
            let hdr = crate::hdr::hdr_enabled() && self.caps.supports_hdr10;
            match guard.as_mut() {
                Some(state) => {
                    if (state.width, state.height, state.format, state.hdr) != (width, height, format, hdr) {
                        self.wait_idle();
                        if let Err(e) = self.backend.resize_swapchain(state.handle, width, height, format, hdr) {
                            tracing::warn!(error = %e, width, height, format = format.0, "host: resize_swapchain failed");
                            return false;
                        }
                        state.width = width;
                        state.height = height;
                        state.format = format;
                        state.hdr = hdr;
                        let _ = crate::hdr::apply_swap_chain(format);
                        tracing::info!(width, height, format = format.0, hdr, frame, "host: swapchain resized");
                    }
                    state.handle
                }
                None => match self.backend.create_swapchain(width, height, format, hdr) {
                    Ok(handle) => {
                        *guard = Some(SwapchainState { handle, width, height, format, hdr });
                        let _ = crate::hdr::apply_swap_chain(format);
                        handle
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "host: create_swapchain failed");
                        return false;
                    }
                },
            }
        };
        let (idx, back) = match self.backend.swapchain_acquire_next(sc) {
            Ok(pair) => pair,
            Err(_) => {
                self.wait_idle();
                let hdr = crate::hdr::hdr_enabled() && self.caps.supports_hdr10;
                if self.backend.resize_swapchain(sc, width, height, format, hdr).is_err() {
                    return false;
                }
                let _ = crate::hdr::apply_swap_chain(format);
                let Ok(pair) = self.backend.swapchain_acquire_next(sc) else {
                    return false;
                };
                pair
            }
        };
        // WSI surfaces may clamp the swapchain extent below the title's requested size.
        let back_desc = self.backend.image_desc(back);
        let back_w = (back_desc.width as u32).max(1);
        let back_h = back_desc.height.max(1);
        let back_fmt = swap_format(back_desc.format).unwrap_or(format);
        let (slot_idx, cmd, prev_fence, is_fresh) = {
            let mut pool = self.present_pool.lock().unwrap_or_else(|e| e.into_inner());
            let slot_i = pool.next % PRESENT_SLOTS;
            pool.next = (slot_i + 1) % PRESENT_SLOTS;
            if slot_i < pool.slots.len() {
                let slot = &pool.slots[slot_i];
                (slot_i, slot.cmd, slot.fence_val, false)
            } else {
                drop(pool);
                let Ok(new_cmd) = self.backend.create_cmd_list(QueueKind::Graphics, true) else {
                    return false;
                };
                let mut pool = self.present_pool.lock().unwrap_or_else(|e| e.into_inner());
                let real_idx = pool.slots.len();
                pool.slots.push(PresentSlot {
                    cmd: new_cmd,
                    fence_val: 0,
                    held_planes: Vec::new(),
                    held_overlay: Vec::new(),
                });
                (real_idx, new_cmd, 0, true)
            }
        };
        if !is_fresh {
            if prev_fence > 0 {
                let wt = Instant::now();
                self.wait_fence_raw(prev_fence);
                PROF_PRESENT_WAIT_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            {
                let mut pool = self.present_pool.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(slot) = pool.slots.get_mut(slot_idx) {
                    slot.held_planes.clear();
                    slot.held_overlay.clear();
                }
            }
            if self.backend.open_cmd_list(cmd).is_err() {
                return false;
            }
        }
        let to_rt = TextureBarrier {
            sync: [BarrierSync::ALL.0, BarrierSync::RENDER_TARGET.0],
            access: [BarrierAccess::COMMON.0, BarrierAccess::RENDER_TARGET.0],
            layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::RENDER_TARGET.0],
            image: back,
            sub: crate::barriers::WHOLE,
            discard: true,
        };
        let base_to_srv = TextureBarrier {
            sync: [BarrierSync::ALL.0, BarrierSync::PIXEL_SHADING.0],
            access: [BarrierAccess::COMMON.0, BarrierAccess::SHADER_RESOURCE.0],
            layout: [BarrierLayout::COMMON.0, BarrierLayout::SHADER_RESOURCE.0],
            image,
            sub: crate::barriers::WHOLE,
            discard: false,
        };
        let base_to_common = TextureBarrier {
            sync: [BarrierSync::PIXEL_SHADING.0, BarrierSync::ALL.0],
            access: [BarrierAccess::SHADER_RESOURCE.0, BarrierAccess::COMMON.0],
            layout: [BarrierLayout::SHADER_RESOURCE.0, BarrierLayout::COMMON.0],
            image,
            sub: crate::barriers::WHOLE,
            discard: false,
        };
        self.backend.cmd_barrier(cmd, &[], &[to_rt, base_to_srv], &[]);
        crate::planes::record(cmd, back, [back_w, back_h], back_fmt, image, format, false);
        self.backend.cmd_barrier(cmd, &[], &[base_to_common], &[]);
        for &(plane_img, plane_fmt) in over {
            let back_between = TextureBarrier {
                sync: [BarrierSync::RENDER_TARGET.0, BarrierSync::RENDER_TARGET.0],
                access: [BarrierAccess::RENDER_TARGET.0, BarrierAccess::RENDER_TARGET.0],
                layout: [BarrierLayout::RENDER_TARGET.0, BarrierLayout::RENDER_TARGET.0],
                image: back,
                sub: crate::barriers::WHOLE,
                discard: false,
            };
            let plane_to_srv = TextureBarrier {
                sync: [BarrierSync::ALL.0, BarrierSync::PIXEL_SHADING.0],
                access: [BarrierAccess::COMMON.0, BarrierAccess::SHADER_RESOURCE.0],
                layout: [BarrierLayout::COMMON.0, BarrierLayout::SHADER_RESOURCE.0],
                image: plane_img,
                sub: crate::barriers::WHOLE,
                discard: false,
            };
            let plane_to_common = TextureBarrier {
                sync: [BarrierSync::PIXEL_SHADING.0, BarrierSync::ALL.0],
                access: [BarrierAccess::SHADER_RESOURCE.0, BarrierAccess::COMMON.0],
                layout: [BarrierLayout::SHADER_RESOURCE.0, BarrierLayout::COMMON.0],
                image: plane_img,
                sub: crate::barriers::WHOLE,
                discard: false,
            };
            self.backend.cmd_barrier(cmd, &[], &[back_between, plane_to_srv], &[]);
            crate::planes::record(cmd, back, [back_w, back_h], back_fmt, plane_img, plane_fmt, true);
            self.backend.cmd_barrier(cmd, &[], &[plane_to_common], &[]);
        }
        let mut back_layout = BarrierLayout::RENDER_TARGET.0;
        let mut back_sync = BarrierSync::RENDER_TARGET.0;
        let mut back_access = BarrierAccess::RENDER_TARGET.0;
        let overlay_bufs = if crate::overlay::shown() {
            let to_copy = TextureBarrier {
                sync: [back_sync, BarrierSync::COPY.0],
                access: [back_access, BarrierAccess::COPY_DEST.0],
                layout: [back_layout, BarrierLayout::COPY_DEST.0],
                image: back,
                sub: crate::barriers::WHOLE,
                discard: false,
            };
            self.backend.cmd_barrier(cmd, &[], &[to_copy], &[]);
            let bufs = crate::overlay::record(cmd, back, back_fmt, back_w, back_h);
            back_layout = BarrierLayout::COPY_DEST.0;
            back_sync = BarrierSync::COPY.0;
            back_access = BarrierAccess::COPY_DEST.0;
            bufs
        } else {
            None
        };
        let want_capture = crate::capture::wanted(frame) || crate::capture::listed(frame);
        let final_layout = if want_capture { BarrierLayout::COMMON.0 } else { BarrierLayout::DISPLAYED.0 };
        let to_final = TextureBarrier {
            sync: [back_sync, BarrierSync::ALL.0],
            access: [back_access, BarrierAccess::COMMON.0],
            layout: [back_layout, final_layout],
            image: back,
            sub: crate::barriers::WHOLE,
            discard: false,
        };
        self.backend.cmd_barrier(cmd, &[], &[to_final], &[]);
        let _ = self.backend.close_cmd_list(cmd);
        let capture_this_frame = want_capture || sync_submit_on() || crate::capture::is_dumping_now();
        let submitted_val = match self.submit_graphics_tagged(QueueKind::Graphics, &[cmd], false, false, SubmitSource::Present) {
            Ok(v) => {
                let mut pool = self.present_pool.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(slot) = pool.slots.get_mut(slot_idx) {
                    slot.fence_val = v;
                    slot.held_planes.clear();
                    slot.held_planes.extend_from_slice(held_planes);
                    slot.held_overlay = overlay_bufs.unwrap_or_default();
                }
                Some(v)
            }
            Err(e) => {
                tracing::warn!(error = %e, frame, "host: present submit failed");
                None
            }
        };
        let cur_ring = PRESENT_RING_IDX.load(Ordering::Relaxed) % 3;
        let next_ring = (cur_ring + 1) % 3;
        if let Some(v) = submitted_val {
            PRESENT_RING_FENCES[cur_ring].store(v, Ordering::Release);
        }
        let ring_fences = std::array::from_fn(|i| PRESENT_RING_FENCES[i].load(Ordering::Acquire));
        let drain_target = compute_drain_target(
            self.sync_config.frame_latency,
            capture_this_frame,
            submitted_val,
            ring_fences,
            cur_ring,
        );
        if let Some(v) = drain_target {
            let wt = Instant::now();
            self.wait_fence_raw(v);
            PROF_PRESENT_WAIT_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
            let rt = Instant::now();
            self.reap_in_flight();
            PROF_WAIT_REAP_NS.fetch_add(rt.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        PRESENT_RING_IDX.store(next_ring, Ordering::Release);
        self.present_seq.fetch_add(1, Ordering::Release);
        self.backend.advance_descriptor_frame();
        let mut is_black = false;
        if want_capture {
            if let Some(black) = crate::capture::capture_image(self, back, back_w, back_h, back_fmt, frame) {
                is_black = black;
            }
            if let Ok(pcmd) = self.backend.create_cmd_list(QueueKind::Graphics, true) {
                let to_present = TextureBarrier {
                    sync: [BarrierSync::ALL.0, BarrierSync::ALL.0],
                    access: [BarrierAccess::COMMON.0, BarrierAccess::COMMON.0],
                    layout: [BarrierLayout::COMMON.0, BarrierLayout::DISPLAYED.0],
                    image: back,
                    sub: crate::barriers::WHOLE,
                    discard: false,
                };
                self.backend.cmd_barrier(pcmd, &[], &[to_present], &[]);
                let _ = self.backend.close_cmd_list(pcmd);
                if let Ok(v) = self.submit_graphics_tagged(QueueKind::Graphics, &[pcmd], false, false, SubmitSource::Present) {
                    let wt = Instant::now();
                    self.wait_fence_raw(v);
                    PROF_PRESENT_WAIT_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                self.backend.destroy_cmd_list(pcmd);
            }
        }
        if let Ok(larp_gpu_abi::PresentStatus::OutOfDate) =
            self.backend.swapchain_present(sc, idx, false, frame)
        {
            self.wait_idle();
            let hdr = crate::hdr::hdr_enabled() && self.caps.supports_hdr10;
            if self.backend.resize_swapchain(sc, width, height, format, hdr).is_ok() {
                let _ = crate::hdr::apply_swap_chain(format);
            }
        }
        if crate::capture::is_dumping_now()
            && crate::capture::dump_frame().is_some_and(|tf| frame >= tf)
        {
            crate::rt::log_stats("dump_frame");
            tracing::info!(
                twins_alive = crate::resource::TWINS[0].load(Ordering::Relaxed),
                twins_failed = crate::resource::TWINS[1].load(Ordering::Relaxed),
                twins_to_depth = crate::resource::TWINS[2].load(Ordering::Relaxed),
                twins_to_colour = crate::resource::TWINS[3].load(Ordering::Relaxed),
                planes_drawn = crate::resource::PLANES[0].load(Ordering::Relaxed),
                planes_not_copied_back = crate::resource::PLANES[1].load(Ordering::Relaxed),
                "dump_frame: depth twin and plane stats"
            );
            crate::capture::flush_dump_frame();
        }
        crate::overlay::perf::frame();
        crate::overlay::perf::presented();
        static PERF_TICK: Mutex<(Option<std::time::Instant>, u64)> = Mutex::new((None, 0));
        let tick_now = std::time::Instant::now();
        let mut tick = PERF_TICK.lock().unwrap_or_else(|e| e.into_inner());
        tick.1 += 1;
        if tick.0.map_or(true, |t| tick_now.duration_since(t) >= std::time::Duration::from_secs(1)) {
            let frames = tick.1.max(1) as f64;
            *tick = (Some(tick_now), 0);
            drop(tick);
            let gpu_pct = self.backend.gpu_busy_percent_and_reset().map(f64::from);
            let copy_mb = COPY_BYTES.swap(0, Ordering::Relaxed) as f64 / (1024.0 * 1024.0) / frames;
            crate::overlay::perf::second(gpu_pct, copy_mb);
        }
        static FPS_WIN: Mutex<(Option<Instant>, u32)> = Mutex::new((None, 0));
        let mut win = FPS_WIN.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(start) = win.0 {
            win.1 += 1;
            let elapsed = tick_now.duration_since(start).as_secs_f64();
            if (win.1 >= 60 || elapsed >= 2.0) && win.1 > 0 && elapsed > 0.0 {
                let n = win.1 as f64;
                *win = (Some(tick_now), 0);
                drop(win);
                let fps = n / elapsed;
                let frame_ms = (elapsed * 1000.0) / n;
                let rss_mb = read_rss_mb();
                let in_flight = self.in_flight.lock().unwrap_or_else(|e| e.into_inner()).entries.len();
                let ns_to_ms = |ns: u64| (ns as f64) / 1_000_000.0 / n;
                let exec_calls = PROF_EXEC_CALLS.swap(0, Ordering::Relaxed) as f64 / n;
                let prep_ms = ns_to_ms(PROF_EXEC_PREP_NS.swap(0, Ordering::Relaxed));
                let submit_ms = ns_to_ms(PROF_EXEC_SUBMIT_NS.swap(0, Ordering::Relaxed));
                let sync_ms = ns_to_ms(PROF_WAIT_SYNC_NS.swap(0, Ordering::Relaxed));
                let hazard_ms = ns_to_ms(PROF_WAIT_HAZARD_NS.swap(0, Ordering::Relaxed));
                let late_met_ms = ns_to_ms(PROF_WAIT_LATE_MET_NS.swap(0, Ordering::Relaxed));
                let reset_ms = ns_to_ms(PROF_WAIT_RESET_NS.swap(0, Ordering::Relaxed));
                let idle_ms = ns_to_ms(PROF_WAIT_IDLE_NS.swap(0, Ordering::Relaxed));
                let present_wait_ms = ns_to_ms(PROF_PRESENT_WAIT_NS.swap(0, Ordering::Relaxed));
                let reap_ms = ns_to_ms(PROF_WAIT_REAP_NS.swap(0, Ordering::Relaxed));
                let b = PROF_SYNC_BACKS.swap(0, Ordering::Relaxed);
                let m = PROF_SYNC_MAPPED.swap(0, Ordering::Relaxed);
                let c = PROF_SYNC_CAP.swap(0, Ordering::Relaxed);
                let o = PROF_SYNC_OTHER.swap(0, Ordering::Relaxed);
                let idle_c = PROF_WAIT_IDLE_CNT.swap(0, Ordering::Relaxed);
                let haz_c = PROF_HAZARD_CNT.swap(0, Ordering::Relaxed);
                let lsig_c = PROF_LATE_SIGNALS.swap(0, Ordering::Relaxed);
                let order_exact = take_late_met_exact();
                let [order_ffw, order_fvw] = crate::queue::take_forced();
                let (dw, dr, dfw, dfs) = self.backend.descriptor_frame_stats();
                static PREV_DESC_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
                let desc_writes = dw.saturating_sub(PREV_DESC_STATS[0].swap(dw, Ordering::Relaxed));
                let desc_replayed = dr.saturating_sub(PREV_DESC_STATS[1].swap(dr, Ordering::Relaxed));
                let desc_flip_waits = dfw.saturating_sub(PREV_DESC_STATS[2].swap(dfw, Ordering::Relaxed));
                let desc_flip_skips = dfs.saturating_sub(PREV_DESC_STATS[3].swap(dfs, Ordering::Relaxed));
                let (race_copies, race_bytes) = crate::shadow::Shadow::race_stats();
                let t = SUBMIT_TALLY.take();
                let per_frame = |s: SubmitSource| t[s as usize] as f64 / n;
                let (sub_main, sub_copy, sub_pre, sub_present) = (per_frame(SubmitSource::Main), per_frame(SubmitSource::Copy), per_frame(SubmitSource::Staged), per_frame(SubmitSource::Present));
                let (sub_wait, sub_bridge, sub_sparse, sub_other) = (per_frame(SubmitSource::Wait), per_frame(SubmitSource::Bridge), per_frame(SubmitSource::Sparse), per_frame(SubmitSource::Other));
                tracing::info!(
                    "fps_telemetry: frame={frame} fps={fps:.1} frame_ms={frame_ms:.2} rss_mb={rss_mb:.0} in_flight={in_flight} exec_calls={exec_calls:.1} prep_ms={prep_ms:.2} submit_ms={submit_ms:.2} sync_ms={sync_ms:.2} hazard_ms={hazard_ms:.2} late_met_ms={late_met_ms:.2} reset_ms={reset_ms:.2} idle_ms={idle_ms:.2} present_wait_ms={present_wait_ms:.2} reap_ms={reap_ms:.2} sync_cnts=[b={b},m={m},c={c},o={o},idle={idle_c},haz={haz_c},lsig={lsig_c}] desc_writes={desc_writes} desc_replayed={desc_replayed} desc_flip_waits={desc_flip_waits} desc_flip_skips={desc_flip_skips} race_copies={race_copies} race_bytes={race_bytes} submits=[main={sub_main:.1},copy={sub_copy:.1},pre={sub_pre:.1},present={sub_present:.1},wait={sub_wait:.1},bridge={sub_bridge:.1},sparse={sub_sparse:.1},other={sub_other:.1}] order=[exact={order_exact},ffw={order_ffw},fvw={order_fvw}]"
                );
                if vk_stats_on() {
                    let mb_per_frame = |bytes: u64| (bytes as f64) / (1024.0 * 1024.0) / n;
                    let cnt_per_frame = |cnt: u64| (cnt as f64) / n;
                    let cs_b = COPY_STAT_COPY_SEND_BYTES.swap(0, Ordering::Relaxed);
                    let cs_c = COPY_STAT_COPY_SEND_CNT.swap(0, Ordering::Relaxed);
                    let ss_b = COPY_STAT_SMALL_SEND_BYTES.swap(0, Ordering::Relaxed);
                    let ss_c = COPY_STAT_SMALL_SEND_CNT.swap(0, Ordering::Relaxed);
                    let sy_b = COPY_STAT_CARD_SYNC_BYTES.swap(0, Ordering::Relaxed);
                    let sy_c = COPY_STAT_CARD_SYNC_CNT.swap(0, Ordering::Relaxed);
                    let cf_b = COPY_STAT_CARD_FETCH_BYTES.swap(0, Ordering::Relaxed);
                    let cf_c = COPY_STAT_CARD_FETCH_CNT.swap(0, Ordering::Relaxed);
                    let rb_b = COPY_STAT_READBACK_BYTES.swap(0, Ordering::Relaxed);
                    let rb_c = COPY_STAT_READBACK_CNT.swap(0, Ordering::Relaxed);
                    let dedup = COPY_STAT_DEDUPED.swap(0, Ordering::Relaxed);
                    let coal = COPY_STAT_COALESCED.swap(0, Ordering::Relaxed);
                    let waw = COPY_STAT_WAW_BARRIERS.swap(0, Ordering::Relaxed);
                    tracing::info!(
                        "copy_stats: frame={frame} copy_send={:.1}/{:.2}MB small_send={:.1}/{:.2}MB card_sync={:.1}/{:.2}MB card_fetch={:.1}/{:.2}MB readback={:.1}/{:.2}MB deduped={:.1} coalesced={:.1} waw_barriers={:.1}",
                        cnt_per_frame(cs_c),
                        mb_per_frame(cs_b),
                        cnt_per_frame(ss_c),
                        mb_per_frame(ss_b),
                        cnt_per_frame(sy_c),
                        mb_per_frame(sy_b),
                        cnt_per_frame(cf_c),
                        mb_per_frame(cf_b),
                        cnt_per_frame(rb_c),
                        mb_per_frame(rb_b),
                        cnt_per_frame(dedup),
                        cnt_per_frame(coal),
                        cnt_per_frame(waw),
                    );
                }
            }
        } else {
            *win = (Some(tick_now), 0);
        }
        memory_lines();
        crate::pipeline::save_lists_soon();
        is_black
    }

    pub(crate) fn present(
        &self,
        texture: &Arc<crate::resource::HostTexture>,
        over: &[Arc<crate::resource::HostTexture>],
        frame: u64,
    ) -> bool {
        let desc = self.backend.image_desc(texture.image);
        let Some(format) = swap_format(desc.format) else {
            tracing::warn!(format = desc.format.0, "present: unsupported base plane format");
            return false;
        };
        let mut width = (desc.width as u32).max(1);
        let mut height = desc.height.max(1);
        let mut over_planes = Vec::with_capacity(over.len());
        let mut held_planes = Vec::with_capacity(1 + over.len());
        held_planes.push(texture.clone());
        for plane in over {
            let pdesc = self.backend.image_desc(plane.image);
            let Some(pfmt) = swap_format(pdesc.format) else {
                continue;
            };
            width = width.max((pdesc.width as u32).max(1));
            height = height.max(pdesc.height.max(1));
            over_planes.push((plane.image, pfmt));
            held_planes.push(plane.clone());
        }
        self.present_planes(texture.image, width, height, format, &over_planes, &held_planes, frame)
    }
}

#[allow(unused_imports)]
use super::*;

impl Host {
    pub(super) fn record_copy_ups(&self, cmd: CmdListHandle, copies: &[CopyUp]) -> (u64, u64) {
        use larp_gpu_abi::{BarrierAccess, BarrierSync, BufferBarrier};
        if copies.is_empty() {
            return (0, 0);
        }
        if copies.len() == 1 {
            let c = &copies[0];
            if c.len == 0 {
                if vk_stats_on() {
                    COPY_STAT_DEDUPED.fetch_add(1, Ordering::Relaxed);
                }
                return (0, 0);
            }
            let region = CopyBufferRegion { dst_offset: c.at, src_offset: c.offset, size: c.len };
            self.backend.cmd_copy_buffer_regions(cmd, c.to, c.from.id(), std::slice::from_ref(&region));
            COPY_BYTES.fetch_add(c.len, Ordering::Relaxed);
            return (1, c.len);
        }
        let mut later: FastMap<BufferId, CopySpans> = FastMap::default();
        let mut keep = vec![false; copies.len()];
        let mut deduped = 0u64;
        for (i, c) in copies.iter().enumerate().rev() {
            if c.len == 0 {
                deduped += 1;
                continue;
            }
            let end = c.at.saturating_add(c.len);
            let spans = later.entry(c.to).or_default();
            if spans.covers(c.at, end) {
                deduped += 1;
            } else {
                keep[i] = true;
                spans.add(c.at, end);
            }
        }
        struct CopyRun {
            to: BufferId,
            at: u64,
            from: BufferId,
            offset: u64,
            len: u64,
        }
        let mut runs: Vec<CopyRun> = Vec::with_capacity(copies.len() - deduped as usize);
        let mut coalesced = 0u64;
        for (i, c) in copies.iter().enumerate() {
            if !keep[i] {
                continue;
            }
            let from = c.from.id();
            if let Some(prev) = runs.last_mut()
                && prev.to == c.to
                && prev.from == from
                && prev.at.checked_add(prev.len) == Some(c.at)
                && prev.offset.checked_add(prev.len) == Some(c.offset)
                && prev.len.checked_add(c.len).is_some()
            {
                prev.len += c.len;
                coalesced += 1;
            } else {
                runs.push(CopyRun { to: c.to, at: c.at, from, offset: c.offset, len: c.len });
            }
        }
        let mut written: FastMap<BufferId, CopySpans> = FastMap::default();
        let mut waw_barriers = 0u64;
        let mut total_bytes = 0u64;
        let mut batcher = CopyRegionBatcher::new();
        let mut emit = |dst, src, regions: &[CopyBufferRegion]| {
            self.backend.cmd_copy_buffer_regions(cmd, dst, src, regions);
        };
        for run in &runs {
            let end = run.at.saturating_add(run.len);
            let spans = written.entry(run.to).or_default();
            if spans.meets(run.at, end) {
                batcher.flush(&mut emit);
                let waw = BufferBarrier {
                    sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
                    access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_DEST.0],
                    buffer: run.to,
                    offset: 0,
                    size: u64::MAX,
                };
                self.backend.cmd_barrier(cmd, &[], &[], &[waw]);
                waw_barriers += 1;
                spans.clear();
            }
            spans.add(run.at, end);
            batcher.push(
                run.to,
                run.from,
                CopyBufferRegion { dst_offset: run.at, src_offset: run.offset, size: run.len },
                &mut emit,
            );
            COPY_BYTES.fetch_add(run.len, Ordering::Relaxed);
            total_bytes = total_bytes.saturating_add(run.len);
        }
        batcher.flush(&mut emit);
        if vk_stats_on() {
            if deduped > 0 {
                COPY_STAT_DEDUPED.fetch_add(deduped, Ordering::Relaxed);
            }
            if coalesced > 0 {
                COPY_STAT_COALESCED.fetch_add(coalesced, Ordering::Relaxed);
            }
            if waw_barriers > 0 {
                COPY_STAT_WAW_BARRIERS.fetch_add(waw_barriers, Ordering::Relaxed);
            }
        }
        (runs.len() as u64, total_bytes)
    }

    pub(crate) fn copy_send(&self, _number: u64, copies: &[CopyUp]) {
        use larp_gpu_abi::{BarrierAccess, BarrierSync, GlobalBarrier};
        if copies.is_empty() {
            return;
        }
        let phase_plan = plan_copy_sync(CopySyncInput {
            phase_count: 1,
            sparse_sent: 0,
            sparse_waited: 0,
            prior_gfx_value: 0,
            has_unwaited_copy: self.has_unwaited_copy(),
        });
        let Ok(cmd) = self.backend.create_cmd_list(QueueKind::Copy, true) else {
            tracing::warn!("host: copy_send failed to create command list");
            return;
        };
        if phase_plan.leading_waw_barrier {
            let inter_copy = GlobalBarrier {
                sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
                access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_DEST.0],
            };
            self.backend.cmd_barrier(cmd, &[inter_copy], &[], &[]);
        }
        let (cnt, bytes) = self.record_copy_ups(cmd, copies);
        if cnt == 0 {
            let _ = self.backend.close_cmd_list(cmd);
            self.backend.destroy_cmd_list(cmd);
            return;
        }
        if let Err(e) = self.backend.close_cmd_list(cmd) {
            tracing::warn!(error = %e, "host: copy_send close failed");
            self.backend.destroy_cmd_list(cmd);
            return;
        }
        match self.submit_copy(cmd, 1, phase_plan.leading_waw_barrier) {
            Ok(Some(v)) => {
                self.retired_copy_cmd_lists
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push_back((v, cmd));
            }
            Ok(None) => {
                self.backend.destroy_cmd_list(cmd);
                return;
            }
            Err(e) => {
                tracing::warn!(error = %e, "host: copy_send submit failed");
                self.backend.destroy_cmd_list(cmd);
                return;
            }
        }
        if vk_stats_on() && cnt > 0 {
            COPY_STAT_COPY_SEND_CNT.fetch_add(cnt, Ordering::Relaxed);
            COPY_STAT_COPY_SEND_BYTES.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    pub(super) fn mips_send(&self, number: u64) {
        use crate::mips::Op;
        use crate::texevents::Hosted;
        use larp_gpu_abi::{
            BarrierAccess, BarrierLayout, BarrierSync, LegacyBarrier, ResourceState, TextureBarrier,
            TextureCopyLocation,
        };
        crate::mips::submission();
        let mut ops = crate::mips::take();
        if ops.is_empty() {
            return;
        }
        struct Seen {
            hosted: Arc<Hosted>,
            image: ImageId,
            state: u32,
            initialized: bool,
        }
        fn init_layout_for_state(state: u32) -> (u32, u32) {
            if state == ResourceState::COPY_DEST.0 {
                (BarrierLayout::COPY_DEST.0, BarrierAccess::COPY_DEST.0)
            } else if state == ResourceState::COPY_SOURCE.0 {
                (BarrierLayout::COPY_SOURCE.0, BarrierAccess::COPY_SOURCE.0)
            } else if state == ResourceState::ALL_SHADER_RESOURCE.0
                || state == ResourceState::PIXEL_SHADER_RESOURCE.0
                || state == ResourceState::NON_PIXEL_SHADER_RESOURCE.0
            {
                (BarrierLayout::SHADER_RESOURCE.0, BarrierAccess::SHADER_RESOURCE.0)
            } else {
                (BarrierLayout::COMMON.0, BarrierAccess::COMMON.0)
            }
        }
        fn find(seen: &mut Vec<Seen>, hosted: &Arc<Hosted>) -> Option<usize> {
            if let Some(i) = seen.iter().position(|s| Arc::ptr_eq(&s.hosted, hosted)) {
                return Some(i);
            }
            let &image = hosted.texture(crate::texevents::Maker::Drain)?;
            let initialized = hosted.ready();
            let state = if initialized { hosted.rest() } else { ResourceState::COPY_DEST.0 };
            seen.push(Seen { hosted: hosted.clone(), image, state, initialized });
            Some(seen.len() - 1)
        }
        fn move_to(
            backend: &'static dyn HostBackend,
            cmd: CmdListHandle,
            seen: &mut [Seen],
            i: usize,
            state: u32,
            barriers: &mut Vec<LegacyBarrier>,
        ) {
            if !seen[i].initialized {
                if !barriers.is_empty() {
                    backend.cmd_legacy_barriers(cmd, &std::mem::take(barriers));
                }
                let (layout, access) = init_layout_for_state(state);
                let init = TextureBarrier {
                    sync: [BarrierSync::ALL.0, BarrierSync::ALL.0],
                    access: [BarrierAccess::COMMON.0, access],
                    layout: [BarrierLayout::UNDEFINED.0, layout],
                    image: seen[i].image,
                    sub: crate::barriers::WHOLE,
                    discard: true,
                };
                backend.cmd_barrier(cmd, &[], &[init], &[]);
                seen[i].initialized = true;
                seen[i].state = state;
            } else if seen[i].state != state {
                barriers.push(LegacyBarrier::ImageTransition {
                    image: seen[i].image,
                    subresource: u32::MAX,
                    before: seen[i].state,
                    after: state,
                });
                seen[i].state = state;
            }
        }
        let Ok(cmd) = self.backend.create_cmd_list(QueueKind::Graphics, true) else {
            tracing::warn!("host: mips_send failed to create command list");
            return;
        };
        let retile_jobs: Vec<_> = ops
            .iter_mut()
            .filter_map(|op| match op {
                Op::Upload { retile, .. } => retile.take(),
                _ => None,
            })
            .collect();
        crate::retile::record_jobs(self.backend, cmd, &retile_jobs);
        let mut seen: Vec<Seen> = Vec::new();
        let mut shows = Vec::new();
        let mut barriers: Vec<LegacyBarrier> = Vec::new();
        for op in &ops {
            match op {
                Op::Upload { into, buffer, copies, .. } => {
                    let Some(i) = find(&mut seen, into) else { continue };
                    move_to(self.backend, cmd, &mut seen, i, ResourceState::COPY_DEST.0, &mut barriers);
                    if !barriers.is_empty() {
                        self.backend.cmd_legacy_barriers(cmd, &std::mem::take(&mut barriers));
                    }
                    for &(subresource, footprint) in copies {
                        let dst = TextureCopyLocation::SubresourceIndex { image: seen[i].image, subresource };
                        let src = TextureCopyLocation::PlacedFootprint { buffer: buffer.id(), footprint };
                        self.backend.cmd_copy_texture_region(cmd, &dst, [0, 0, 0], &src, None);
                        COPY_BYTES.fetch_add(footprint_bytes(&footprint), Ordering::Relaxed);
                    }
                }
                Op::Copy { from, into, subresources } => {
                    let (Some(f), Some(i)) = (find(&mut seen, from), find(&mut seen, into)) else {
                        continue;
                    };
                    move_to(self.backend, cmd, &mut seen, f, ResourceState::COPY_SOURCE.0, &mut barriers);
                    move_to(self.backend, cmd, &mut seen, i, ResourceState::COPY_DEST.0, &mut barriers);
                    if !barriers.is_empty() {
                        self.backend.cmd_legacy_barriers(cmd, &std::mem::take(&mut barriers));
                    }
                    for &(source, destination) in subresources {
                        let dst = TextureCopyLocation::SubresourceIndex {
                            image: seen[i].image,
                            subresource: destination,
                        };
                        let src = TextureCopyLocation::SubresourceIndex {
                            image: seen[f].image,
                            subresource: source,
                        };
                        self.backend.cmd_copy_texture_region(cmd, &dst, [0, 0, 0], &src, None);
                    }
                }
                Op::Shows { handle, hosted } => {
                    let _ = find(&mut seen, hosted);
                    shows.push((*handle, hosted.clone()));
                }
            }
        }
        for i in 0..seen.len() {
            let rest = seen[i].hosted.rest();
            move_to(self.backend, cmd, &mut seen, i, rest, &mut barriers);
        }
        if !barriers.is_empty() {
            self.backend.cmd_legacy_barriers(cmd, &barriers);
        }
        if !self.submit_cmd_async(cmd) {
            return;
        }
        for s in &seen {
            s.hosted.drained();
        }
        for (handle, hosted) in &shows {
            hosted.set_sent(number);
            crate::texevents::handle_sent(*handle, hosted);
            crate::mips::sent(*handle);
        }
        drop(seen);
        drop(ops);
        drop(retile_jobs);
        for (handle, _) in shows {
            let slots = crate::texevents::slots_showing(handle);
            crate::mips::remade(slots.len() as u64);
            for slot in slots {
                crate::descriptor::remake(slot, crate::descriptor::host::By::Drain);
            }
        }
    }

    pub(super) fn texture_drain(&self, number: u64, mut drained: crate::texevents::Drained) {
        use larp_gpu_abi::{
            BarrierAccess, BarrierLayout, BarrierSync, LegacyBarrier, ResourceState, TextureBarrier,
            TextureCopyLocation,
        };
        for (handle, hosted) in drained.unbind {
            crate::texevents::linger(handle, hosted, number);
        }
        if !drained.uploads.is_empty() {
            let retile_jobs: Vec<_> = drained.uploads.iter_mut().filter_map(|u| u.retile.take()).collect();
            let read = crate::texevents::shader_read();
            let mut seen = std::collections::BTreeSet::new();
            let textures: Vec<(&crate::texevents::Hosted, ImageId)> = drained
                .uploads
                .iter()
                .map(|u| &*u.hosted)
                .filter(|h| seen.insert(std::ptr::from_ref(*h) as usize))
                .filter_map(|h| Some((h, *h.texture(crate::texevents::Maker::Drain)?)))
                .collect();
            if let Ok(cmd) = self.backend.create_cmd_list(QueueKind::Graphics, true) {
                let mut init_barriers = Vec::new();
                let mut to_copy = Vec::new();
                for &(h, image) in &textures {
                    if h.ready() {
                        to_copy.push(LegacyBarrier::ImageTransition {
                            image,
                            subresource: u32::MAX,
                            before: read,
                            after: ResourceState::COPY_DEST.0,
                        });
                    } else {
                        // Fresh Vulkan images start in UNDEFINED rather than COPY_DEST.
                        init_barriers.push(TextureBarrier {
                            sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
                            access: [BarrierAccess::COMMON.0, BarrierAccess::COPY_DEST.0],
                            layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::COPY_DEST.0],
                            image,
                            sub: crate::barriers::WHOLE,
                            discard: true,
                        });
                    }
                }
                if !init_barriers.is_empty() {
                    self.backend.cmd_barrier(cmd, &[], &init_barriers, &[]);
                }
                if !to_copy.is_empty() {
                    self.backend.cmd_legacy_barriers(cmd, &to_copy);
                }
                crate::retile::record_jobs(self.backend, cmd, &retile_jobs);
                for upload in &drained.uploads {
                    let Some((buffer, copies)) = upload.copies() else { continue };
                    let Some(&image) = upload.hosted.made() else { continue };
                    for (subresource, footprint) in copies {
                        let dst = TextureCopyLocation::SubresourceIndex { image, subresource };
                        let src = TextureCopyLocation::PlacedFootprint { buffer: buffer.id(), footprint };
                        self.backend.cmd_copy_texture_region(cmd, &dst, [0, 0, 0], &src, None);
                        COPY_BYTES.fetch_add(footprint_bytes(&footprint), Ordering::Relaxed);
                    }
                }
                let to_read: Vec<LegacyBarrier> = textures
                    .iter()
                    .map(|&(_, image)| LegacyBarrier::ImageTransition {
                        image,
                        subresource: u32::MAX,
                        before: ResourceState::COPY_DEST.0,
                        after: read,
                    })
                    .collect();
                if !to_read.is_empty() {
                    self.backend.cmd_legacy_barriers(cmd, &to_read);
                }
                if self.submit_cmd_async(cmd) {
                    for (h, _) in &textures {
                        h.set_sent(number);
                    }
                }
                drop(retile_jobs);
            } else {
                tracing::warn!("host: texture_drain failed to create command list");
            }
        }
        for handle in drained.mirrors {
            crate::descriptor::mirror_now(handle);
        }
    }

    pub(super) fn texture_send(&self, number: u64) {
        self.mips_send(number);
        if let Some(drained) = crate::texevents::take() {
            self.texture_drain(number, drained);
        }
        let due = crate::texevents::due();
        if !due.is_empty() {
            let began = Instant::now();
            for handle in due {
                crate::descriptor::mirror_now(handle);
                crate::texevents::tried(handle);
            }
            crate::texevents::flips_took(began.elapsed().as_micros() as u64);
        }
        for (handle, hosted) in crate::texevents::lingered(finished()) {
            if let Some(&image) = hosted.made()
                && crate::descriptor::unmake_shown(handle, image)
            {
                crate::slotfree::nulled(
                    handle,
                    false,
                    || "a released texture of the registry".to_string(),
                    || "by the end of a linger".to_string(),
                );
                crate::texevents::nulled();
            }
        }
    }

    pub(super) fn take_small_sends(&self, number: u64) -> Vec<crate::shadow::OwnedSend> {
        let mut owned = if crate::shadow::owned_sends_waiting() {
            crate::shadow::owned_sends(number)
        } else {
            Vec::new()
        };
        if owned.len() > 1 {
            let mut keep = vec![false; owned.len()];
            let mut max_len: FastMap<BufferId, u64> = FastMap::default();
            let mut dropped = 0u64;
            for (i, send) in owned.iter().enumerate().rev() {
                let entry = max_len.entry(send.copy.buffer).or_insert(0);
                if send.len > *entry {
                    *entry = send.len;
                    keep[i] = true;
                } else {
                    dropped += 1;
                }
            }
            if dropped > 0 {
                let mut idx = 0usize;
                owned.retain(|_| {
                    let k = keep[idx];
                    idx += 1;
                    k
                });
                if vk_stats_on() {
                    COPY_STAT_DEDUPED.fetch_add(dropped, Ordering::Relaxed);
                }
            }
        }
        if owned.len() == 1 && owned[0].len == 0 {
            owned.clear();
        }
        owned
    }
}

#[allow(unused_imports)]
use super::*;

fn card_direct_reads(
    dirty: &[(Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)],
    picks: &[(usize, BufferId)],
) -> impl Iterator<Item = war_diag::WarRange> {
    picks.iter().flat_map(move |&(idx, staging)| {
        dirty[idx].1.iter().filter(|&&(a, b)| b > a).map(move |&(a, b)| war_diag::WarRange {
            space: WarSpace::Buffer(staging),
            lo: a as u64,
            hi: b as u64,
            kind: WarKind::MappedWrite,
        })
    })
}

impl Host {
    pub(super) fn record_side_sends(
        &self,
        mut object_uploads: Vec<crate::texevents::ObjectUpload>,
        small_readback: Vec<crate::shadow::OwnedSend>,
    ) -> SideSendBatch {
        use larp_gpu_abi::{
            BarrierAccess, BarrierLayout, BarrierSync, GlobalBarrier, TextureBarrier, TextureCopyLocation,
        };
        let mut batch = SideSendBatch::default();
        crate::titleslab::flush_retired();

        let card_dirty_batch = if crate::shadow::has_card_dirty() {
            let seq = self.card_send_seq.fetch_add(1, Ordering::AcqRel) + 1;
            let dirty = crate::shadow::card_dirty(seq);
            if dirty.is_empty() {
                self.card_send_submitted.fetch_max(seq, Ordering::Release);
                None
            } else {
                Some((seq, dirty))
            }
        } else {
            None
        };

        enum CardUploadTarget {
            Ring(BufferId, *mut u8, RingReserve),
            Temp(OwnedBuffer, *mut u8),
            Direct(Vec<(usize, BufferId)>),
        }

        let mut card_mapped_plan: Option<(
            u64,
            Vec<(Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
            Vec<(usize, *mut u8)>,
            CardUploadTarget,
        )> = None;

        if let Some((seq, dirty)) = card_dirty_batch {
            let mut total = 0u64;
            let mut picks: Vec<(usize, BufferId)> = Vec::with_capacity(dirty.len());
            let mut all_mapped = true;
            for (idx, (shadow, ranges)) in dirty.iter().enumerate() {
                let Some((&staging, _, _)) = shadow.card_sides() else {
                    continue;
                };
                let mut shadow_bytes = 0u64;
                for &(a, b) in ranges {
                    if b > a {
                        shadow_bytes = shadow_bytes.saturating_add((b - a) as u64);
                    }
                }
                if shadow_bytes > 0 {
                    total = total.saturating_add(shadow_bytes);
                    if self.backend.buffer_mapped_ptr(staging).is_none() {
                        all_mapped = false;
                    }
                    picks.push((idx, staging));
                }
            }
            if total == 0 {
                self.card_send_submitted.fetch_max(seq, Ordering::Release);
            } else if all_mapped {
                let target = self.reserve_card_ring(total).map(|(id, ptr, res)| CardUploadTarget::Ring(id, ptr, res)).or_else(|| {
                    let (up_id, up_ptr) = self.upload_buffer(MemoryPool::Upload, total)?;
                    Some(CardUploadTarget::Temp(OwnedBuffer::new(up_id), up_ptr))
                });
                if let Some(target) = target {
                    let mut ptrs = Vec::with_capacity(dirty.len());
                    for (idx, (shadow, ranges)) in dirty.iter().enumerate() {
                        let Some((&staging, _, _)) = shadow.card_sides() else {
                            continue;
                        };
                        if ranges.iter().any(|&(a, b)| b > a)
                            && let Some(src_ptr) = self.backend.buffer_mapped_ptr(staging)
                        {
                            ptrs.push((idx, src_ptr));
                        }
                    }
                    card_mapped_plan = Some((seq, dirty, ptrs, target));
                } else {
                    card_mapped_plan = Some((seq, dirty, Vec::new(), CardUploadTarget::Direct(picks)));
                }
            } else {
                card_mapped_plan = Some((seq, dirty, Vec::new(), CardUploadTarget::Direct(picks)));
            }
        }

        let slab_copies = if crate::titleslab::has_pending_copies() { crate::titleslab::take_pending_copies() } else { Vec::new() };

        let readback_copies: Vec<CopyUp> = small_readback
            .iter()
            .map(|send| CopyUp {
                class: if send.copy.uploaded() { CopyClass::Object } else { CopyClass::Taken },
                to: send.copy.buffer,
                from: send.upload.clone(),
                offset: send.offset,
                at: 0,
                len: send.len,
            })
            .collect();

        let has_objects = !object_uploads.is_empty();
        let has_buf_copies = !readback_copies.is_empty() || card_mapped_plan.is_some() || !slab_copies.is_empty();
        if !has_objects && !has_buf_copies {
            return batch;
        }

        let Ok(cmd) = self.backend.create_cmd_list(QueueKind::Graphics, true) else {
            tracing::warn!("host: record_side_sends failed to create command list");
            return batch;
        };

        if has_objects {
            let mut seen = std::collections::BTreeSet::new();
            let mut to_copy = Vec::new();
            let mut to_srv = Vec::new();
            for u in &object_uploads {
                if !seen.insert(Arc::as_ptr(&u.host) as usize) {
                    continue;
                }
                batch.object_hosts.push(u.host.clone());
                for (sub, layout) in u.host.layouts() {
                    let (sync, access, discard) = if layout == crate::barriers::LAYOUT_UNDEFINED {
                        (BarrierSync::NONE.0, BarrierAccess::NO_ACCESS.0, true)
                    } else {
                        (BarrierSync::ALL.0, BarrierAccess::COMMON.0, false)
                    };
                    to_copy.push(TextureBarrier {
                        sync: [sync, BarrierSync::COPY.0],
                        access: [access, BarrierAccess::COPY_DEST.0],
                        layout: [layout, BarrierLayout::COPY_DEST.0],
                        image: u.host.image,
                        sub,
                        discard,
                    });
                    to_srv.push(TextureBarrier {
                        sync: [BarrierSync::COPY.0, BarrierSync::ALL_SHADING.0],
                        access: [BarrierAccess::COPY_DEST.0, BarrierAccess::SHADER_RESOURCE.0],
                        layout: [BarrierLayout::COPY_DEST.0, BarrierLayout::SHADER_RESOURCE.0],
                        image: u.host.image,
                        sub,
                        discard: false,
                    });
                }
            }
            self.backend.cmd_barrier(cmd, &[], &to_copy, &[]);
            let retile_jobs: Vec<_> = object_uploads.iter_mut().filter_map(|u| u.retile.take()).collect();
            crate::retile::record_jobs(self.backend, cmd, &retile_jobs);
            batch.held.push(Box::new(retile_jobs));
            for u in &object_uploads {
                for &(subresource, footprint) in &u.copies {
                    let dst = TextureCopyLocation::SubresourceIndex { image: u.host.image, subresource };
                    let src = TextureCopyLocation::PlacedFootprint { buffer: u.buffer.id(), footprint };
                    self.backend.cmd_copy_texture_region(cmd, &dst, [0, 0, 0], &src, None);
                    COPY_BYTES.fetch_add(footprint_bytes(&footprint), Ordering::Relaxed);
                }
            }
            self.backend.cmd_barrier(cmd, &[], &to_srv, &[]);
            batch.held.push(Box::new(object_uploads));
        }

        if has_buf_copies {
            let direct = matches!(&card_mapped_plan, Some((_, _, _, CardUploadTarget::Direct(_))));
            let read = if slab_copies.is_empty() && !direct { 0 } else { BarrierAccess::COPY_SOURCE.0 };
            let before = GlobalBarrier {
                sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
                access: [BarrierAccess::COMMON.0, BarrierAccess::COPY_DEST.0 | read],
            };
            self.backend.cmd_barrier(cmd, &[before], &[], &[]);

            if !readback_copies.is_empty() {
                let (cnt, bytes) = self.record_copy_ups(cmd, &readback_copies);
                batch.small_send_stats = (cnt, bytes);
                drop(readback_copies);
                batch.held.push(Box::new(small_readback));
            }

            if let Some((seq, dirty, ptrs, target)) = card_mapped_plan {
                let staged = match target {
                    CardUploadTarget::Ring(id, ptr, res) => Ok((id, ptr, res.offset, Some(res), None)),
                    CardUploadTarget::Temp(buf, ptr) => Ok((buf.id(), ptr, 0, None, Some(buf))),
                    CardUploadTarget::Direct(picks) => Err(picks),
                };
                match staged {
                    Err(picks) => {
                        batch.card_sync_stats = self.record_card_direct(cmd, &dirty, &picks);
                        if war_diag::war_on() {
                            batch.war_reads.extend(card_direct_reads(&dirty, &picks));
                        }
                        batch.card_seq = Some(seq);
                        batch.held.push(Box::new(dirty));
                    }
                    Ok((up_id, up_ptr, base_off, reserve_opt, temp_opt)) => {
                        let mut off = 0u64;
                        let mut sync_cnt = 0u64;
                        let mut batcher = CopyRegionBatcher::new();
                        let mut emit = |dst, src, regions: &[CopyBufferRegion]| {
                            self.backend.cmd_copy_buffer_regions(cmd, dst, src, regions);
                        };
                        for (idx, src_ptr) in ptrs {
                            let (shadow, ranges) = &dirty[idx];
                            for &(a, b) in ranges {
                                if b > a {
                                    let bytes = b - a;
                                    let len = bytes as u64;
                                    // SAFETY: staging covers [a, b) and upload slice is mapped for all dirty bytes.
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            src_ptr.add(a),
                                            up_ptr.add((base_off + off) as usize),
                                            bytes,
                                        );
                                    }
                                    batcher.push(
                                        shadow.buffer,
                                        up_id,
                                        CopyBufferRegion { dst_offset: a as u64, src_offset: base_off + off, size: len },
                                        &mut emit,
                                    );
                                    COPY_BYTES.fetch_add(len, Ordering::Relaxed);
                                    crate::shadow::CARD_STATS[0].fetch_add(len, Ordering::Relaxed);
                                    off += len;
                                    sync_cnt += 1;
                                }
                            }
                            crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                        }
                        batcher.flush(&mut emit);
                        if reserve_opt.is_some() && war_diag::war_on() {
                            batch.war_reads.push(war_diag::WarRange {
                                space: WarSpace::Buffer(up_id),
                                lo: base_off,
                                hi: base_off + off,
                                kind: WarKind::CardRing,
                            });
                        }
                        batch.card_seq = Some(seq);
                        batch.card_ring_reserve = reserve_opt;
                        batch.card_sync_stats = (sync_cnt, off);
                        if let Some(temp_buf) = temp_opt {
                            batch.held.push(Box::new(temp_buf));
                        }
                        batch.held.push(Box::new(dirty));
                    }
                }
            }

            if !slab_copies.is_empty() {
                let mut batcher = CopyRegionBatcher::new();
                let mut emit = |dst, src, regions: &[CopyBufferRegion]| {
                    self.backend.cmd_copy_buffer_regions(cmd, dst, src, regions);
                };
                let mut written: FastMap<BufferId, CopySpans> = FastMap::default();
                let waw = GlobalBarrier {
                    sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
                    access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_DEST.0],
                };
                for op in &slab_copies {
                    let end = op.dst_offset.saturating_add(op.size);
                    if written.get(&op.dst).is_some_and(|spans| spans.meets(op.dst_offset, end)) {
                        batcher.flush(&mut emit);
                        self.backend.cmd_barrier(cmd, &[waw], &[], &[]);
                        written.clear();
                    }
                    written.entry(op.dst).or_default().add(op.dst_offset, end);
                    let region = CopyBufferRegion { dst_offset: op.dst_offset, src_offset: op.src_offset, size: op.size };
                    batcher.push(op.dst, op.src, region, &mut emit);
                    COPY_BYTES.fetch_add(op.size, Ordering::Relaxed);
                }
                batcher.flush(&mut emit);
                batch.slab_copy_dsts = slab_copies.iter().map(|op| op.dst).collect();
                batch.held.push(Box::new(slab_copies));
            }

            let trailing = GlobalBarrier {
                sync: [BarrierSync::COPY.0, BarrierSync::ALL.0],
                access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COMMON.0],
            };
            self.backend.cmd_barrier(cmd, &[trailing], &[], &[]);
        }

        if let Err(e) = self.backend.close_cmd_list(cmd) {
            tracing::warn!(error = %e, "host: record_side_sends close failed");
            self.backend.destroy_cmd_list(cmd);
            batch.card_ring_reserve = None;
            batch.card_seq = None;
            batch.object_hosts.clear();
            batch.slab_copy_dsts.clear();
            batch.war_reads.clear();
            return batch;
        }
        for h in batch.object_hosts.drain(..) {
            h.stated(crate::barriers::WHOLE, BarrierLayout::SHADER_RESOURCE.0);
        }
        batch.cmd = Some(cmd);
        batch
    }

    pub(super) fn commit_side_send(&self, side: &mut SideSendBatch, fence_val: u64) {
        if let Some(res) = side.card_ring_reserve.take() {
            let mut guard = self.card_ring.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ring) = guard.as_mut() {
                ring.state.commit(res, fence_val);
            }
        }
        if let Some(seq) = side.card_seq.take() {
            self.card_send_submitted.fetch_max(seq, Ordering::Release);
        }
        if !side.slab_copy_dsts.is_empty() {
            crate::titleslab::note_submitted_copies(&side.slab_copy_dsts, fence_val);
            side.slab_copy_dsts.clear();
        }
        if vk_stats_on() {
            if side.small_send_stats.0 > 0 {
                COPY_STAT_SMALL_SEND_CNT.fetch_add(side.small_send_stats.0, Ordering::Relaxed);
                COPY_STAT_SMALL_SEND_BYTES.fetch_add(side.small_send_stats.1, Ordering::Relaxed);
            }
            if side.card_sync_stats.0 > 0 {
                COPY_STAT_CARD_SYNC_CNT.fetch_add(side.card_sync_stats.0, Ordering::Relaxed);
                COPY_STAT_CARD_SYNC_BYTES.fetch_add(side.card_sync_stats.1, Ordering::Relaxed);
            }
        }
    }
}

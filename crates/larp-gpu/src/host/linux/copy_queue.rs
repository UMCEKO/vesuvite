#[allow(unused_imports)]
use super::*;

impl Host {
    pub(super) fn card_sync_unmapped(
        &self,
        seq: u64,
        entries: &[(&Arc<crate::shadow::Shadow>, BufferId, Option<*mut u8>, &[(usize, usize)])],
    ) {
        use larp_gpu_abi::{BarrierAccess, BarrierSync, GlobalBarrier};
        let Ok(cmd) = self.backend.create_cmd_list(QueueKind::Graphics, true) else {
            tracing::warn!("host: card_sync_before unmapped fallback failed to create command list");
            return;
        };
        let before = GlobalBarrier {
            sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COMMON.0, BarrierAccess::COPY_DEST.0],
        };
        let trailing = GlobalBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::ALL.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COMMON.0],
        };
        self.backend.cmd_barrier(cmd, &[before], &[], &[]);
        let mut sync_cnt = 0u64;
        let mut sync_bytes = 0u64;
        let mut batcher = CopyRegionBatcher::new();
        let mut emit = |dst, src, regions: &[CopyBufferRegion]| {
            self.backend.cmd_copy_buffer_regions(cmd, dst, src, regions);
        };
        for &(shadow, staging, _, ranges) in entries {
            for &(a, b) in ranges {
                if b > a {
                    let len = (b - a) as u64;
                    batcher.push(
                        shadow.buffer,
                        staging,
                        CopyBufferRegion { dst_offset: a as u64, src_offset: a as u64, size: len },
                        &mut emit,
                    );
                    COPY_BYTES.fetch_add(len, Ordering::Relaxed);
                    crate::shadow::CARD_STATS[0].fetch_add(len, Ordering::Relaxed);
                    sync_cnt += 1;
                    sync_bytes = sync_bytes.saturating_add(len);
                }
            }
            crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
        }
        batcher.flush(&mut emit);
        self.backend.cmd_barrier(cmd, &[trailing], &[], &[]);
        self.submit_and_wait_cmd(cmd);
        self.card_send_submitted.fetch_max(seq, Ordering::Release);
        if vk_stats_on() && sync_cnt > 0 {
            COPY_STAT_CARD_SYNC_CNT.fetch_add(sync_cnt, Ordering::Relaxed);
            COPY_STAT_CARD_SYNC_BYTES.fetch_add(sync_bytes, Ordering::Relaxed);
        }
    }

    pub(super) fn reserve_card_ring(&self, total: u64) -> Option<(BufferId, *mut u8, RingReserve)> {
        if total == 0 || total > CARD_UPLOAD_RING_MAX_BYTES {
            return None;
        }
        let completed = self.completed_fence_value();
        let mut old_ring: Option<CardUploadRing> = None;
        let mut guard = self.card_ring.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let cap = total.max(CARD_UPLOAD_RING_BYTES).next_power_of_two().min(CARD_UPLOAD_RING_MAX_BYTES);
            if let Some((buf_id, ptr)) = self.upload_buffer(MemoryPool::Upload, cap) {
                *guard = Some(CardUploadRing {
                    buffer: OwnedBuffer::new(buf_id),
                    ptr,
                    state: UploadRingState::new(cap),
                });
            }
        }
        if let Some(ring) = guard.as_mut() {
            if let Some(res) = ring.state.reserve(completed, total) {
                return Some((ring.buffer.id(), ring.ptr, res));
            }
            if ring.state.cap < CARD_UPLOAD_RING_MAX_BYTES {
                let next_cap = (ring.state.cap * 2)
                    .max(total.next_power_of_two())
                    .min(CARD_UPLOAD_RING_MAX_BYTES);
                if let Some((buf_id, ptr)) = self.upload_buffer(MemoryPool::Upload, next_cap) {
                    let mut fresh = CardUploadRing {
                        buffer: OwnedBuffer::new(buf_id),
                        ptr,
                        state: UploadRingState::new(next_cap),
                    };
                    let res = fresh.state.reserve(completed, total);
                    old_ring = guard.replace(fresh);
                    let picked = res.and_then(|r| {
                        let cur = guard.as_ref()?;
                        Some((cur.buffer.id(), cur.ptr, r))
                    });
                    drop(guard);
                    drop(old_ring);
                    return picked;
                }
            }
        }
        drop(guard);
        drop(old_ring);
        None
    }

    pub(super) fn record_and_submit_copy_queue(
        &self,
        pieces_copies: Vec<CopyUp>,
        small_owned: Vec<crate::shadow::OwnedSend>,
        heap_sends: Option<(Vec<crate::heapfeed::Queued>, BufferId)>,
    ) -> CopyQueueBatch {
        use larp_gpu_abi::{BarrierAccess, BarrierSync, GlobalBarrier};
        let mut batch = CopyQueueBatch::default();

        let small_copies: Vec<CopyUp> = small_owned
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

        let heap_copies: Vec<CopyUp> = heap_sends
            .as_ref()
            .map(|(queued, buffer)| {
                queued
                    .iter()
                    .map(|q| CopyUp {
                        class: CopyClass::Heap,
                        to: *buffer,
                        from: q.buffer.clone(),
                        offset: q.offset,
                        at: q.at,
                        len: q.len,
                    })
                    .collect()
            })
            .unwrap_or_default();

        let has_pieces = pieces_copies.iter().any(|c| c.len > 0);
        let has_small = small_copies.iter().any(|c| c.len > 0);
        let has_heap = heap_copies.iter().any(|c| c.len > 0);
        let phase_count = usize::from(has_pieces) + usize::from(has_small) + usize::from(has_heap);
        let phase_plan = plan_copy_sync(CopySyncInput {
            phase_count,
            sparse_sent: 0,
            sparse_waited: 0,
            prior_gfx_value: 0,
            has_unwaited_copy: self.has_unwaited_copy(),
        });
        if !phase_plan.submit_copy {
            return batch;
        }

        let Ok(cmd) = self.backend.create_cmd_list(QueueKind::Copy, true) else {
            tracing::warn!("host: record_and_submit_copy_queue failed to create Copy command list");
            return batch;
        };
        let inter_phase = GlobalBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_DEST.0],
        };
        if phase_plan.leading_waw_barrier {
            self.backend.cmd_barrier(cmd, &[inter_phase], &[], &[]);
        }
        let mut recorded_phases = 0usize;

        if has_pieces {
            let (cnt, bytes) = self.record_copy_ups(cmd, &pieces_copies);
            if cnt > 0 {
                recorded_phases += 1;
            }
            crate::pieces::sent(&pieces_copies);
            batch.copy_send_stats.0 += cnt;
            batch.copy_send_stats.1 = batch.copy_send_stats.1.saturating_add(bytes);
            batch.held.push(Box::new(pieces_copies));
        }

        if has_small {
            if phase_plan.inter_phase_barrier && recorded_phases > 0 {
                self.backend.cmd_barrier(cmd, &[inter_phase], &[], &[]);
            }
            let (cnt, bytes) = self.record_copy_ups(cmd, &small_copies);
            if cnt > 0 {
                recorded_phases += 1;
            }
            batch.small_send_stats = (cnt, bytes);
            drop(small_copies);
            batch.held.push(Box::new(small_owned));
        }

        if has_heap {
            if phase_plan.inter_phase_barrier && recorded_phases > 0 {
                self.backend.cmd_barrier(cmd, &[inter_phase], &[], &[]);
            }
            let (cnt, bytes) = self.record_copy_ups(cmd, &heap_copies);
            if cnt > 0 {
                recorded_phases += 1;
            }
            batch.copy_send_stats.0 += cnt;
            batch.copy_send_stats.1 = batch.copy_send_stats.1.saturating_add(bytes);
            drop(heap_copies);
            if let Some((queued, _)) = heap_sends {
                let owned_bufs: Vec<OwnedBuffer> =
                    queued.into_iter().filter(|q| q.arena.is_none()).map(|q| q.buffer).collect();
                if !owned_bufs.is_empty() {
                    batch.held.push(Box::new(owned_bufs));
                }
            }
        }

        if recorded_phases == 0 {
            let _ = self.backend.close_cmd_list(cmd);
            self.backend.destroy_cmd_list(cmd);
            batch.held.clear();
            return batch;
        }

        if let Err(e) = self.backend.close_cmd_list(cmd) {
            tracing::warn!(error = %e, "host: record_and_submit_copy_queue close failed");
            self.backend.destroy_cmd_list(cmd);
            batch.held.clear();
            return batch;
        }

        match self.submit_copy(cmd, recorded_phases, phase_plan.leading_waw_barrier) {
            Ok(Some(v)) => {
                batch.cmd = Some(cmd);
                batch.fence_val = Some(v);
            }
            Ok(None) => {
                self.backend.destroy_cmd_list(cmd);
                batch.held.clear();
            }
            Err(e) => {
                tracing::warn!(error = %e, "host: record_and_submit_copy_queue submit failed");
                self.backend.destroy_cmd_list(cmd);
                batch.held.clear();
            }
        }
        batch
    }
}

use super::*;

impl CmdManager {
    pub fn queue_submit(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
    ) -> BackendResult<()> {
        self.queue_submit_synced(queue, lists, waits, signals, &[], None)
    }

    pub fn queue_submit_synced(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
        bin_waits: &[(vk::Semaphore, vk::PipelineStageFlags2)],
        extra_signal: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        self.reap_deferred_retires();
        const INLINE_LISTS: usize = 16;
        let mut raw_stack = [vk::CommandBuffer::null(); INLINE_LISTS];
        let mut raw_heap = Vec::new();
        let mut pinned_mask = 0u32;
        if lists.len() > INLINE_LISTS {
            raw_heap.reserve(lists.len());
            for &h in lists {
                let slot_arc = self
                    .get_slot(h)
                    .ok_or(BackendError::InvalidHandle("cmd_list"))?;
                let slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(idx) = slot.frame_set {
                    pinned_mask |= 1u32 << (idx & 31);
                }
                raw_heap.push(slot.buf);
            }
        } else {
            for (i, &h) in lists.iter().enumerate() {
                let slot_arc = self
                    .get_slot(h)
                    .ok_or(BackendError::InvalidHandle("cmd_list"))?;
                let slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(idx) = slot.frame_set {
                    pinned_mask |= 1u32 << (idx & 31);
                }
                raw_stack[i] = slot.buf;
            }
        }
        while pinned_mask != 0 {
            let idx = pinned_mask.trailing_zeros() as u8;
            pinned_mask &= pinned_mask - 1;
            self.descriptors.sync_pinned_set_before_submit(&self.device, idx)?;
        }
        let raw_bufs: &[vk::CommandBuffer] = if lists.len() > INLINE_LISTS {
            raw_heap.as_slice()
        } else {
            &raw_stack[..lists.len()]
        };
        if raw_bufs.is_empty() {
            let mut eff_sig_stack = [(FenceHandle::from_parts(0, 0), 0u64); INLINE_LISTS];
            let mut eff_sig_heap = Vec::new();
            let eff_signals: &[(FenceHandle, u64)] = if let Some(extra) = extra_signal {
                if signals.len() < INLINE_LISTS {
                    eff_sig_stack[..signals.len()].copy_from_slice(signals);
                    eff_sig_stack[signals.len()] = extra;
                    &eff_sig_stack[..=signals.len()]
                } else {
                    eff_sig_heap.reserve(signals.len() + 1);
                    eff_sig_heap.extend_from_slice(signals);
                    eff_sig_heap.push(extra);
                    eff_sig_heap.as_slice()
                }
            } else {
                signals
            };
            self.device.diag.record_submit();
            return self
                .device
                .queue_submit_raw(queue, raw_bufs, waits, eff_signals, bin_waits, &[]);
        }
        let mut fallback_sig = extra_signal;
        let res = {
            let mut state = self.init_state.lock().unwrap_or_else(|e| e.into_inner());
            let q_idx = queue_index(queue);
            let used_internal = signals.is_empty() && extra_signal.is_none();
            let auto_sig = if used_internal {
                let s = (state.fallback_fences[q_idx], state.fallback_seqs[q_idx]);
                fallback_sig = Some(s);
                Some(s)
            } else {
                extra_signal
            };
            let mut eff_sig_stack = [(FenceHandle::from_parts(0, 0), 0u64); INLINE_LISTS];
            let mut eff_sig_heap = Vec::new();
            let eff_signals: &[(FenceHandle, u64)] = if let Some(extra) = auto_sig {
                if signals.len() < INLINE_LISTS {
                    eff_sig_stack[..signals.len()].copy_from_slice(signals);
                    eff_sig_stack[signals.len()] = extra;
                    &eff_sig_stack[..=signals.len()]
                } else {
                    eff_sig_heap.reserve(signals.len() + 1);
                    eff_sig_heap.extend_from_slice(signals);
                    eff_sig_heap.push(extra);
                    eff_sig_heap.as_slice()
                }
            } else {
                signals
            };
            let (pending_imgs, pending_bufs) = self.resources.drain_pending_inits();
            let r = if pending_imgs.is_empty() && pending_bufs.is_empty() {
                if state.last_init_seq > state.queue_synced[q_idx] {
                    let wait_seq = state.last_init_seq;
                    let mut wait_stack = [(FenceHandle::from_parts(0, 0), 0u64); INLINE_LISTS];
                    let mut wait_heap = Vec::new();
                    let all_waits: &[(FenceHandle, u64)] = if waits.len() < INLINE_LISTS {
                        wait_stack[..waits.len()].copy_from_slice(waits);
                        wait_stack[waits.len()] = (state.fence, wait_seq);
                        &wait_stack[..=waits.len()]
                    } else {
                        wait_heap.reserve(waits.len() + 1);
                        wait_heap.extend_from_slice(waits);
                        wait_heap.push((state.fence, wait_seq));
                        wait_heap.as_slice()
                    };
                    self.device.diag.record_submit();
                    let r = self
                        .device
                        .queue_submit_raw(queue, raw_bufs, all_waits, eff_signals, bin_waits, &[]);
                    if r.is_ok() {
                        state.queue_synced[q_idx] = wait_seq;
                    }
                    r
                } else {
                    self.device.diag.record_submit();
                    self.device
                        .queue_submit_raw(queue, raw_bufs, waits, eff_signals, bin_waits, &[])
                }
            } else {
                let completed = self.device.fence_completed_value(state.fence);
                while let Some(&(seq, pool, buf)) = state.in_flight.front() {
                    if seq <= completed {
                        state.in_flight.pop_front();
                        if state.free.len() < MAX_RECYCLED_INIT_POOLS {
                            state.free.push((pool, buf));
                        } else {
                            unsafe {
                                self.device.raw.destroy_command_pool(pool, None);
                            }
                        }
                    } else {
                        break;
                    }
                }
                let (pool, init_buf) = if let Some((pool, buf)) = state.free.pop() {
                    unsafe {
                        self.device
                            .raw
                            .reset_command_pool(pool, vk::CommandPoolResetFlags::empty())
                            .map_err(|e| vk_err("reset_command_pool(init)", e))?;
                    }
                    (pool, buf)
                } else {
                    let family = self.device.queue(QueueKind::Graphics).family;
                    let pool_info = vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
                    let pool = unsafe { self.device.raw.create_command_pool(&pool_info, None) }
                        .map_err(|e| vk_err("create_command_pool(init)", e))?;
                    let alloc_info = vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1);
                    let buf = match unsafe { self.device.raw.allocate_command_buffers(&alloc_info) }
                    {
                        Ok(bufs) => bufs[0],
                        Err(e) => {
                            unsafe { self.device.raw.destroy_command_pool(pool, None) };
                            return Err(vk_err("allocate_command_buffers(init)", e));
                        }
                    };
                    (pool, buf)
                };
                if let Err(e) = self.record_init_cmd_buf(init_buf, &pending_imgs, &pending_bufs) {
                    state.free.push((pool, init_buf));
                    return Err(e);
                }
                let seq = state.next_seq;
                let gfx_q = self.device.queue(QueueKind::Graphics);
                let cur_q = self.device.queue(queue);
                let same_as_gfx = queue == QueueKind::Graphics
                    || (cur_q.family == gfx_q.family && cur_q.index == gfx_q.index);
                if same_as_gfx {
                    let mut buf_stack = [vk::CommandBuffer::null(); INLINE_LISTS];
                    let mut buf_heap = Vec::new();
                    let submit_bufs: &[vk::CommandBuffer] = if raw_bufs.len() < INLINE_LISTS {
                        buf_stack[0] = init_buf;
                        buf_stack[1..=raw_bufs.len()].copy_from_slice(raw_bufs);
                        &buf_stack[..=raw_bufs.len()]
                    } else {
                        buf_heap.reserve(raw_bufs.len() + 1);
                        buf_heap.push(init_buf);
                        buf_heap.extend_from_slice(raw_bufs);
                        buf_heap.as_slice()
                    };
                    let mut sig_stack = [(FenceHandle::from_parts(0, 0), 0u64); INLINE_LISTS];
                    let mut sig_heap = Vec::new();
                    let all_signals: &[(FenceHandle, u64)] = if eff_signals.len() < INLINE_LISTS {
                        sig_stack[..eff_signals.len()].copy_from_slice(eff_signals);
                        sig_stack[eff_signals.len()] = (state.fence, seq);
                        &sig_stack[..=eff_signals.len()]
                    } else {
                        sig_heap.reserve(eff_signals.len() + 1);
                        sig_heap.extend_from_slice(eff_signals);
                        sig_heap.push((state.fence, seq));
                        sig_heap.as_slice()
                    };
                    self.device.diag.record_submit();
                    let r = self.device.queue_submit_raw(
                        QueueKind::Graphics,
                        submit_bufs,
                        waits,
                        all_signals,
                        bin_waits,
                        &[],
                    );
                    if r.is_ok() {
                        state.next_seq += 1;
                        state.last_init_seq = seq;
                        state.queue_synced[0] = seq;
                        state.queue_synced[q_idx] = seq;
                        state.in_flight.push_back((seq, pool, init_buf));
                    } else {
                        state.free.push((pool, init_buf));
                    }
                    r
                } else {
                    let init_signals = [(state.fence, seq)];
                    if let Err(e) = self.device.queue_submit_raw(
                        QueueKind::Graphics,
                        &[init_buf],
                        &[],
                        &init_signals,
                        &[],
                        &[],
                    ) {
                        state.free.push((pool, init_buf));
                        return Err(e);
                    }
                    state.next_seq += 1;
                    state.last_init_seq = seq;
                    state.queue_synced[0] = seq;
                    state.in_flight.push_back((seq, pool, init_buf));
                    let mut wait_stack = [(FenceHandle::from_parts(0, 0), 0u64); INLINE_LISTS];
                    let mut wait_heap = Vec::new();
                    let all_waits: &[(FenceHandle, u64)] = if waits.len() < INLINE_LISTS {
                        wait_stack[..waits.len()].copy_from_slice(waits);
                        wait_stack[waits.len()] = (state.fence, seq);
                        &wait_stack[..=waits.len()]
                    } else {
                        wait_heap.reserve(waits.len() + 1);
                        wait_heap.extend_from_slice(waits);
                        wait_heap.push((state.fence, seq));
                        wait_heap.as_slice()
                    };
                    self.device.diag.record_submit();
                    let r = self
                        .device
                        .queue_submit_raw(queue, raw_bufs, all_waits, eff_signals, bin_waits, &[]);
                    if r.is_ok() {
                        state.queue_synced[q_idx] = seq;
                    }
                    r
                }
            };
            if r.is_ok() && used_internal {
                state.fallback_seqs[q_idx] = state.fallback_seqs[q_idx].saturating_add(1);
            }
            r
        };
        if res.is_ok() {
            self.mark_lists_submitted(lists, signals, fallback_sig);
        }
        res
    }

    pub(super) fn record_init_cmd_buf(
        &self,
        buf: vk::CommandBuffer,
        pending_imgs: &[VkImageEntry],
        pending_bufs: &[crate::resource::VkBufferEntry],
    ) -> BackendResult<()> {
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.device
                .raw
                .begin_command_buffer(buf, &begin)
                .map_err(|e| vk_err("begin_command_buffer(init)", e))?;
        }
        if !pending_imgs.is_empty() {
            let img_barriers: Vec<vk::ImageMemoryBarrier2<'_>> = pending_imgs
                .iter()
                .map(|img| {
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                        .src_access_mask(vk::AccessFlags2::NONE)
                        .dst_stage_mask(
                            vk::PipelineStageFlags2::ALL_TRANSFER
                                | vk::PipelineStageFlags2::ALL_COMMANDS,
                        )
                        .dst_access_mask(
                            vk::AccessFlags2::TRANSFER_WRITE
                                | vk::AccessFlags2::MEMORY_READ
                                | vk::AccessFlags2::MEMORY_WRITE,
                        )
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(img.image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: img.aspect,
                            base_mip_level: 0,
                            level_count: img.mip_levels,
                            base_array_layer: 0,
                            layer_count: img.array_layers,
                        })
                })
                .collect();
            let dep = vk::DependencyInfo::default().image_memory_barriers(&img_barriers);
            unsafe {
                self.device.raw.cmd_pipeline_barrier2(buf, &dep);
            }
            let zero_color = vk::ClearColorValue { uint32: [0; 4] };
            let zero_depth = vk::ClearDepthStencilValue {
                depth: 0.0,
                stencil: 0,
            };
            for img in pending_imgs {
                if !img.can_clear || img.desc.sample_desc.count > 1 {
                    continue;
                }
                let range = vk::ImageSubresourceRange {
                    aspect_mask: img.aspect,
                    base_mip_level: 0,
                    level_count: img.mip_levels,
                    base_array_layer: 0,
                    layer_count: img.array_layers,
                };
                unsafe {
                    if img
                        .aspect
                        .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
                    {
                        self.device.raw.cmd_clear_depth_stencil_image(
                            buf,
                            img.image,
                            vk::ImageLayout::GENERAL,
                            &zero_depth,
                            std::slice::from_ref(&range),
                        );
                    } else {
                        self.device.raw.cmd_clear_color_image(
                            buf,
                            img.image,
                            vk::ImageLayout::GENERAL,
                            &zero_color,
                            std::slice::from_ref(&range),
                        );
                    }
                }
            }
        }
        for b in pending_bufs {
            let fill_size = b.vk_size & !3;
            if fill_size > 0 {
                unsafe {
                    self.device
                        .raw
                        .cmd_fill_buffer(buf, b.buffer, 0, fill_size, 0);
                }
            }
        }
        let post_barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
        let post_dep =
            vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&post_barrier));
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(buf, &post_dep);
            self.device
                .raw
                .end_command_buffer(buf)
                .map_err(|e| vk_err("end_command_buffer(init)", e))?;
        }
        Ok(())
    }
}

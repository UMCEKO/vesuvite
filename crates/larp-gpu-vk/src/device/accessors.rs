use super::*;

impl VkDevice {
    pub fn host_query_reset(&self) -> bool {
        self.has_host_query_reset
    }

    pub fn max_update_after_bind_descriptors(&self) -> u32 {
        self.max_update_after_bind_descriptors_in_all_pools
    }

    pub fn has_dedicated_copy_queue(&self) -> bool {
        self.copy_queue.family != self.graphics_queue.family
    }

    pub fn buffer_sharing_families(&self) -> Option<[u32; 2]> {
        self.has_dedicated_copy_queue()
            .then_some([self.graphics_queue.family, self.copy_queue.family])
    }

    pub fn queue(&self, kind: QueueKind) -> &QueueSlot {
        match kind {
            QueueKind::Graphics => &self.graphics_queue,
            QueueKind::Compute => {
                if self.compute_queue.family == self.graphics_queue.family
                    && self.compute_queue.index == self.graphics_queue.index
                {
                    &self.graphics_queue
                } else {
                    &self.compute_queue
                }
            }
            QueueKind::Copy => {
                if self.copy_queue.family == self.graphics_queue.family
                    && self.copy_queue.index == self.graphics_queue.index
                {
                    &self.graphics_queue
                } else if self.copy_queue.family == self.compute_queue.family
                    && self.copy_queue.index == self.compute_queue.index
                {
                    &self.compute_queue
                } else {
                    &self.copy_queue
                }
            }
        }
    }

    pub fn create_fence(&self, initial_value: u64) -> BackendResult<FenceHandle> {
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(initial_value);
        let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        let sem = unsafe { self.raw.create_semaphore(&create_info, None) }
            .map_err(|e| vk_err("vkCreateSemaphore", e))?;
        Ok(self.fences.insert(FenceHandle::from_parts, sem))
    }

    pub fn destroy_fence(&self, fence: FenceHandle) {
        if let Some(sem) = self.fences.remove(fence, |h| (h.index(), h.generation())) {
            unsafe { self.raw.destroy_semaphore(sem, None) };
        }
    }

    pub fn fence_semaphore(&self, fence: FenceHandle) -> Option<vk::Semaphore> {
        self.fences.get(fence, |h| (h.index(), h.generation()))
    }

    pub fn fence_value_raw(&self, fence: FenceHandle) -> Option<u64> {
        let sem = self.fence_semaphore(fence)?;
        unsafe { self.raw.get_semaphore_counter_value(sem) }.ok()
    }

    pub fn fence_completed_value(&self, fence: FenceHandle) -> u64 {
        let Some(val) = self.fence_value_raw(fence) else {
            return 0;
        };
        self.busy_tracker.on_fence_observed(fence, val);
        val
    }

    pub fn fence_wait_cpu(
        &self,
        fence: FenceHandle,
        value: u64,
        timeout_ns: u64,
    ) -> BackendResult<bool> {
        let sem = self
            .fence_semaphore(fence)
            .ok_or(BackendError::InvalidHandle("fence"))?;
        let sems = [sem];
        let vals = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        match unsafe { self.raw.wait_semaphores(&info, timeout_ns) } {
            Ok(()) => {
                self.busy_tracker.on_fence_observed(fence, value);
                Ok(true)
            }
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.dump_gpu_hang_diagnostics_for(larp_gpu_abi::HangReason::DeviceLost);
                Err(vk_err("vkWaitSemaphores", vk::Result::ERROR_DEVICE_LOST))
            }
            Err(e) => Err(vk_err("vkWaitSemaphores", e)),
        }
    }

    pub fn queue_submit_raw(
        &self,
        kind: QueueKind,
        cmd_bufs: &[vk::CommandBuffer],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
        bin_waits: &[(vk::Semaphore, vk::PipelineStageFlags2)],
        bin_signals: &[vk::Semaphore],
    ) -> BackendResult<()> {
        const INLINE_SUBMIT: usize = 16;
        let wait_total = waits.len() + bin_waits.len();
        let mut wait_stack = [vk::SemaphoreSubmitInfo::default(); INLINE_SUBMIT];
        let mut wait_heap = Vec::new();
        let mut wait_len = 0usize;
        if wait_total > INLINE_SUBMIT {
            wait_heap.reserve(wait_total);
        }
        for &(fence, value) in waits {
            let sem = self
                .fence_semaphore(fence)
                .ok_or(BackendError::InvalidHandle("fence"))?;
            let info = vk::SemaphoreSubmitInfo::default()
                .semaphore(sem)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            if wait_total > INLINE_SUBMIT {
                wait_heap.push(info);
            } else {
                wait_stack[wait_len] = info;
                wait_len += 1;
            }
        }
        for &(sem, stage) in bin_waits {
            let info = vk::SemaphoreSubmitInfo::default()
                .semaphore(sem)
                .stage_mask(stage);
            if wait_total > INLINE_SUBMIT {
                wait_heap.push(info);
            } else {
                wait_stack[wait_len] = info;
                wait_len += 1;
            }
        }
        let wait_slice = if wait_total > INLINE_SUBMIT {
            wait_heap.as_slice()
        } else {
            &wait_stack[..wait_len]
        };

        let mut cmd_stack = [vk::CommandBufferSubmitInfo::default(); INLINE_SUBMIT];
        let mut cmd_heap = Vec::new();
        if cmd_bufs.len() > INLINE_SUBMIT {
            cmd_heap.reserve(cmd_bufs.len());
            for &cb in cmd_bufs {
                cmd_heap.push(vk::CommandBufferSubmitInfo::default().command_buffer(cb));
            }
        } else {
            for (i, &cb) in cmd_bufs.iter().enumerate() {
                cmd_stack[i] = vk::CommandBufferSubmitInfo::default().command_buffer(cb);
            }
        }
        let cmd_slice = if cmd_bufs.len() > INLINE_SUBMIT {
            cmd_heap.as_slice()
        } else {
            &cmd_stack[..cmd_bufs.len()]
        };

        let signal_total = signals.len() + bin_signals.len();
        let mut signal_stack = [vk::SemaphoreSubmitInfo::default(); INLINE_SUBMIT];
        let mut signal_heap = Vec::new();
        let mut signal_len = 0usize;
        if signal_total > INLINE_SUBMIT {
            signal_heap.reserve(signal_total);
        }
        for &(fence, value) in signals {
            let sem = self
                .fence_semaphore(fence)
                .ok_or(BackendError::InvalidHandle("fence"))?;
            let info = vk::SemaphoreSubmitInfo::default()
                .semaphore(sem)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            if signal_total > INLINE_SUBMIT {
                signal_heap.push(info);
            } else {
                signal_stack[signal_len] = info;
                signal_len += 1;
            }
        }
        for &sem in bin_signals {
            let info = vk::SemaphoreSubmitInfo::default()
                .semaphore(sem)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            if signal_total > INLINE_SUBMIT {
                signal_heap.push(info);
            } else {
                signal_stack[signal_len] = info;
                signal_len += 1;
            }
        }
        let signal_slice = if signal_total > INLINE_SUBMIT {
            signal_heap.as_slice()
        } else {
            &signal_stack[..signal_len]
        };

        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(wait_slice)
            .command_buffer_infos(cmd_slice)
            .signal_semaphore_infos(signal_slice);

        let slot = self.queue(kind);
        let already_lost = self.diag.is_device_lost();
        let res = {
            let guard = slot.queue.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { self.raw.queue_submit2(*guard, &[submit], vk::Fence::null()) }
        };
        let rec = (!(already_lost && res == Err(vk::Result::ERROR_DEVICE_LOST))).then(|| {
            self.submit_record(
                kind,
                cmd_bufs,
                waits,
                signals,
                bin_waits.len(),
                bin_signals.len(),
                res,
            )
        });
        let in_flight = (res.is_ok() && !cmd_bufs.is_empty()).then_some((kind, signals));
        self.busy_tracker.record_ring_and_submit(rec, in_flight);
        match res {
            Ok(()) => {
                if !cmd_bufs.is_empty() {
                    crate::prof::inc_submits(cmd_bufs.len() as u64);
                }
                Ok(())
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.dump_gpu_hang_diagnostics_for(larp_gpu_abi::HangReason::DeviceLost);
                Err(vk_err("vkQueueSubmit2", vk::Result::ERROR_DEVICE_LOST))
            }
            Err(e) => Err(vk_err("vkQueueSubmit2", e)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn submit_record(
        &self,
        kind: QueueKind,
        cmd_bufs: &[vk::CommandBuffer],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
        bin_waits: usize,
        bin_signals: usize,
        res: Result<(), vk::Result>,
    ) -> crate::diag::SubmitRecord {
        use crate::diag::{REC_CMDS, REC_SEMS, SubmitRecord};
        let mut rec = SubmitRecord {
            queue: kind as usize as u8,
            cmd_count: cmd_bufs.len() as u32,
            wait_count: waits.len() as u32,
            wait_more: waits.len().saturating_sub(REC_SEMS) as u32,
            signal_count: signals.len() as u32,
            signal_more: signals.len().saturating_sub(REC_SEMS) as u32,
            bin_waits: bin_waits as u32,
            bin_signals: bin_signals as u32,
            submit_seq: self.diag.last_submit_seq(),
            last_marker_id: self.diag.last_marker_id(),
            result_raw: res.err().map_or(0, |e| e.as_raw()),
            ..Default::default()
        };
        for (dst, cmd) in rec.cmds.iter_mut().zip(cmd_bufs.iter().take(REC_CMDS)) {
            *dst = cmd.as_raw();
        }
        for (dst, w) in rec.waits.iter_mut().zip(waits) {
            *dst = Some(*w);
        }
        for (dst, s) in rec.signals.iter_mut().zip(signals) {
            *dst = Some(*s);
        }
        rec
    }

    pub fn queue_signal(
        &self,
        kind: QueueKind,
        fence: FenceHandle,
        value: u64,
    ) -> BackendResult<()> {
        self.queue_submit_raw(kind, &[], &[], &[(fence, value)], &[], &[])
    }

    pub fn queue_wait(&self, kind: QueueKind, fence: FenceHandle, value: u64) -> BackendResult<()> {
        self.queue_submit_raw(kind, &[], &[(fence, value)], &[], &[], &[])
    }

    pub fn format_supports_rt_uav(&self, vk_fmt: vk::Format) -> bool {
        if vk_fmt == vk::Format::UNDEFINED {
            return false;
        }
        let props = unsafe {
            self.instance
                .instance
                .get_physical_device_format_properties(self.instance.physical_device, vk_fmt)
        };
        props.optimal_tiling_features.contains(
            vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::STORAGE_IMAGE,
        )
    }

    pub fn format_supports_typed_uav_load(&self, vk_fmt: vk::Format) -> bool {
        if vk_fmt == vk::Format::UNDEFINED {
            return false;
        }
        let props = unsafe {
            self.instance
                .instance
                .get_physical_device_format_properties(self.instance.physical_device, vk_fmt)
        };
        props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
            || props
                .buffer_features
                .contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER)
    }

    pub fn set_debug_name(&self, obj_type: vk::ObjectType, handle: u64, name: &str) {
        let Some(du) = &self.ext_debug_utils else {
            return;
        };
        let Ok(cname) = CString::new(name) else {
            return;
        };
        let mut info = vk::DebugUtilsObjectNameInfoEXT::default().object_name(&cname);
        info.object_type = obj_type;
        info.object_handle = handle;
        let _ = unsafe { du.set_debug_utils_object_name(&info) };
    }

    pub fn emit_breadcrumb_for_cmd(
        &self,
        cmd: vk::CommandBuffer,
        cmd_raw: u64,
        in_rendering: bool,
        label: &str,
    ) -> u32 {
        let id = self.diag.next_marker_for_cmd(cmd_raw, label);
        if let Some(cp) = self.ext_diag_checkpoints.as_ref() {
            unsafe {
                cp.cmd_set_checkpoint(cmd, (id as usize) as *const std::ffi::c_void);
            }
        }
        // vkCmdFillBuffer is forbidden inside dynamic rendering.
        if !in_rendering {
            let buf = self.diag.buffer();
            if buf != vk::Buffer::null() {
                unsafe {
                    self.raw.cmd_fill_buffer(cmd, buf, 0, 4, id);
                }
            }
        }
        id
    }

    pub fn emit_breadcrumb(&self, cmd: vk::CommandBuffer, in_rendering: bool, label: &str) -> u32 {
        self.emit_breadcrumb_for_cmd(cmd, cmd.as_raw(), in_rendering, label)
    }

    pub fn gpu_busy_percent_and_reset(&self) -> Option<f32> {
        for fence in self.busy_tracker.pending_fences() {
            let _ = self.fence_completed_value(fence);
        }
        self.busy_tracker.take_percent_and_reset()
    }

    pub fn wait_idle(&self) {
        let _g = self
            .graphics_queue
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _c = self
            .compute_queue
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _cp = self
            .copy_queue
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _of = self
            .optical_flow_queue
            .as_ref()
            .map(|q| q.queue.lock().unwrap_or_else(|e| e.into_inner()));
        let _ = unsafe { self.raw.device_wait_idle() };
        self.busy_tracker.on_wait_idle();
    }
}

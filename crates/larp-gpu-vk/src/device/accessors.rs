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
                self.diag.mark_device_lost();
                self.dump_gpu_hang_diagnostics();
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
        let res = {
            let guard = slot.queue.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { self.raw.queue_submit2(*guard, &[submit], vk::Fence::null()) }
        };
        match res {
            Ok(()) => {
                if !cmd_bufs.is_empty() {
                    self.busy_tracker.on_submit(kind, signals);
                    crate::prof::inc_submits(cmd_bufs.len() as u64);
                }
                Ok(())
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.diag.mark_device_lost();
                self.dump_gpu_hang_diagnostics();
                Err(vk_err("vkQueueSubmit2", vk::Result::ERROR_DEVICE_LOST))
            }
            Err(e) => Err(vk_err("vkQueueSubmit2", e)),
        }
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

    pub fn dump_gpu_hang_diagnostics(&self) {
        let submit_seq = self.diag.last_submit_seq();
        let last_id = self.diag.last_marker_id();
        let last_label = self
            .diag
            .label_for(last_id)
            .unwrap_or_else(|| "<none>".to_string());
        let host_id = self.diag.read_host_marker();
        let host_cmd_raw = self.diag.cmd_for(host_id).unwrap_or(0);
        let host_label = self
            .diag
            .label_for(host_id)
            .unwrap_or_else(|| "<none>".to_string());
        tracing::error!(
            submit_seq,
            last_marker_id = last_id,
            last_marker_label = %last_label,
            host_marker_id = host_id,
            host_cmd_raw = format_args!("{host_cmd_raw:#x}"),
            host_label = %host_label,
            clamp_hits = self.diag.clamp_hit_count(),
            device_lost = self.diag.is_device_lost(),
            "vk gpu hang diagnostics"
        );
        if host_cmd_raw != 0 {
            for (marker_id, label) in self.diag.recent_for_cmd(host_cmd_raw, host_id, 32) {
                tracing::error!(
                    cmd_raw = format_args!("{host_cmd_raw:#x}"),
                    marker_id,
                    label = %label,
                    "vk diag recent marker on host cmdlist"
                );
            }
            for (marker_id, label) in self.diag.pending_for_cmd(host_cmd_raw, host_id, last_id, 8) {
                tracing::error!(
                    cmd_raw = format_args!("{host_cmd_raw:#x}"),
                    marker_id,
                    label = %label,
                    "vk diag pending marker on host cmdlist"
                );
            }
        }
        if host_id > 0 && last_id > host_id {
            let end = last_id.min(host_id.saturating_add(8));
            for next_id in (host_id + 1)..=end {
                let next_label = self
                    .diag
                    .label_for(next_id)
                    .unwrap_or_else(|| "<unknown>".to_string());
                tracing::error!(
                    marker_id = next_id,
                    label = %next_label,
                    "vk diag pending marker after host breadcrumb"
                );
            }
        }
        for tap in self.diag.collect_indirect_taps(host_id, host_cmd_raw) {
            let [x, y, z] = tap.words;
            tracing::error!(
                marker_id = tap.marker_id,
                cmd_raw = format_args!("{:#x}", tap.cmd_raw),
                kind = tap.kind,
                arg_va = format_args!("{:#x}", tap.arg_va),
                arg_off = format_args!("{:#x}", tap.arg_offset),
                max = tap.max_count,
                raw = format_args!("[{x:#x}, {y:#x}, {z:#x}]"),
                dec = format_args!("[{x}, {y}, {z}]"),
                "vk diag indirect tap"
            );
        }
        if let Some(cp) = self.ext_diag_checkpoints.as_ref() {
            self.dump_queue_checkpoints(cp, "graphics", &self.graphics_queue);
            let compute_distinct = self.compute_queue.family != self.graphics_queue.family
                || self.compute_queue.index != self.graphics_queue.index;
            if compute_distinct {
                self.dump_queue_checkpoints(cp, "compute", &self.compute_queue);
            }
            let copy_distinct = (self.copy_queue.family != self.graphics_queue.family
                || self.copy_queue.index != self.graphics_queue.index)
                && (self.copy_queue.family != self.compute_queue.family
                    || self.copy_queue.index != self.compute_queue.index);
            if copy_distinct {
                self.dump_queue_checkpoints(cp, "copy", &self.copy_queue);
            }
        }
        if self.diag.is_device_lost()
            && let Some(fault) = self.ext_device_fault.as_ref()
        {
            self.dump_device_fault_info(fault);
        }
    }

    pub(super) fn dump_queue_checkpoints(
        &self,
        cp: &ash::nv::device_diagnostic_checkpoints::Device,
        queue_name: &str,
        slot: &QueueSlot,
    ) {
        let guard = slot.queue.lock().unwrap_or_else(|e| e.into_inner());
        let len = unsafe { cp.get_queue_checkpoint_data_len(*guard) };
        if len == 0 {
            return;
        }
        let mut data = vec![vk::CheckpointDataNV::default(); len];
        let mut count = len as u32;
        unsafe {
            (cp.fp().get_queue_checkpoint_data_nv)(*guard, &mut count, data.as_mut_ptr());
        }
        drop(guard);
        data.truncate(count as usize);
        for entry in &data {
            let id = entry.p_checkpoint_marker as usize as u32;
            let label = self
                .diag
                .label_for(id)
                .unwrap_or_else(|| "<unknown>".to_string());
            tracing::error!(
                queue = queue_name,
                stage = ?entry.stage,
                marker_id = id,
                label = %label,
                "vk diag checkpoint"
            );
        }
    }

    pub(super) fn dump_device_fault_info(&self, fault: &ash::ext::device_fault::Device) {
        let mut counts = vk::DeviceFaultCountsEXT::default();
        let res = unsafe {
            (fault.fp().get_device_fault_info_ext)(
                fault.device(),
                &mut counts,
                std::ptr::null_mut(),
            )
        };
        if res != vk::Result::SUCCESS && res != vk::Result::INCOMPLETE {
            tracing::error!(result = ?res, "vkGetDeviceFaultInfoEXT count query failed");
            return;
        }
        let mut addrs = vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
        let mut vendors = vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
        let mut binary = vec![0u8; counts.vendor_binary_size as usize];
        let mut info = vk::DeviceFaultInfoEXT::default();
        if !addrs.is_empty() {
            info.p_address_infos = addrs.as_mut_ptr();
        }
        if !vendors.is_empty() {
            info.p_vendor_infos = vendors.as_mut_ptr();
        }
        if !binary.is_empty() {
            info.p_vendor_binary_data = binary.as_mut_ptr().cast();
        }
        let res2 = unsafe {
            (fault.fp().get_device_fault_info_ext)(fault.device(), &mut counts, &mut info)
        };
        if res2 != vk::Result::SUCCESS && res2 != vk::Result::INCOMPLETE {
            tracing::error!(result = ?res2, "vkGetDeviceFaultInfoEXT query failed");
            return;
        }
        let desc = info
            .description_as_c_str()
            .ok()
            .and_then(|s| s.to_str().ok())
            .unwrap_or("<non-utf8>");
        tracing::error!(
            description = %desc,
            address_count = counts.address_info_count,
            vendor_count = counts.vendor_info_count,
            vendor_binary_bytes = counts.vendor_binary_size,
            "vk EXT_device_fault summary"
        );
        for v in &vendors[..(counts.vendor_info_count as usize).min(vendors.len())] {
            let vdesc = v
                .description_as_c_str()
                .ok()
                .and_then(|s| s.to_str().ok())
                .unwrap_or("<non-utf8>");
            tracing::error!(
                description = %vdesc,
                vendor_fault_code = v.vendor_fault_code,
                vendor_fault_data = v.vendor_fault_data,
                "vk EXT_device_fault vendor info"
            );
        }
        for a in &addrs[..(counts.address_info_count as usize).min(addrs.len())] {
            tracing::error!(
                address_type = ?a.address_type,
                reported_address = format_args!("{:#018x}", a.reported_address),
                address_precision = a.address_precision,
                "vk EXT_device_fault address"
            );
        }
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

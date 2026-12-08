use std::collections::HashMap;

use super::*;

pub(super) struct UnsubmittedGfxTracker {
    active: HashMap<(u32, u32), u64>,
}

impl UnsubmittedGfxTracker {
    pub(super) fn new() -> Self {
        Self {
            active: HashMap::new(),
        }
    }

    pub(super) fn begin(&mut self, handle: (u32, u32), record_gen: u64) {
        self.active.insert(handle, record_gen);
    }

    pub(super) fn remove(&mut self, handle: (u32, u32)) {
        self.active.remove(&handle);
    }

    pub(super) fn safe_gen(&self) -> u64 {
        self.active.values().copied().min().unwrap_or(u64::MAX)
    }
}

pub(super) fn eds3_updates(
    prev: Option<&DynamicGraphicsState>,
    next: &DynamicGraphicsState,
    caps: crate::device::Eds3Caps,
) -> (Option<bool>, Option<vk::PolygonMode>) {
    let depth_clip = if caps.depth_clip
        && prev.is_none_or(|p| p.depth_clip_enable != next.depth_clip_enable)
    {
        Some(next.depth_clip_enable)
    } else {
        None
    };
    let polygon_mode = if caps.polygon_mode
        && prev.is_none_or(|p| p.polygon_mode != next.polygon_mode)
    {
        Some(next.polygon_mode)
    } else {
        None
    };
    (depth_clip, polygon_mode)
}

impl CmdManager {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: Arc<VkDevice>,
        resources: Arc<ResourceStore>,
        descriptors: Arc<DescriptorManager>,
        pipelines: Arc<PipelineManager>,
        rt: Arc<RtManager>,
        shaders: Arc<InternalShaders>,
        timing: Arc<TimingManager>,
        prof: Arc<GpuProfiler>,
    ) -> BackendResult<Self> {
        let init_fence = device.create_fence(0)?;
        let mut fallback_fences = [FenceHandle::from_parts(0, 0); 3];
        for (i, slot) in fallback_fences.iter_mut().enumerate() {
            match device.create_fence(0) {
                Ok(f) => *slot = f,
                Err(err) => {
                    for prev in &fallback_fences[..i] {
                        device.destroy_fence(*prev);
                    }
                    device.destroy_fence(init_fence);
                    return Err(err);
                }
            }
        }
        let limits = unsafe {
            device
                .instance
                .instance
                .get_physical_device_properties(device.instance.physical_device)
                .limits
        };
        Ok(Self {
            device,
            resources,
            descriptors,
            pipelines,
            rt,
            shaders,
            timing,
            prof,
            lists: HandleTable::new(),
            pool_cache: Mutex::new(CmdPoolCache {
                free: [Vec::new(), Vec::new(), Vec::new()],
                deferred: VecDeque::new(),
                deferred_pipelines: VecDeque::new(),
            }),
            unsubmitted_gfx: Mutex::new(UnsubmittedGfxTracker::new()),
            init_state: Mutex::new(InitCmdState {
                fence: init_fence,
                next_seq: 1,
                fallback_fences,
                fallback_seqs: [1; 3],
                last_init_seq: 0,
                queue_synced: [0; 3],
                in_flight: VecDeque::new(),
                free: Vec::new(),
            }),
            max_framebuffer_width: limits.max_framebuffer_width.max(1),
            max_framebuffer_height: limits.max_framebuffer_height.max(1),
            max_framebuffer_layers: limits.max_framebuffer_layers.max(1),
            warn_budget: AtomicU32::new(16),
        })
    }

    pub(super) fn warn_limited(&self, msg: impl std::fmt::Display) {
        if self
            .warn_budget
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .is_ok()
        {
            tracing::warn!(target: "larp_gpu_vk::cmd", "{msg}");
        }
    }

    pub(super) fn get_slot(&self, cmd: CmdListHandle) -> Option<Arc<Mutex<CmdListSlot>>> {
        self.lists.get(cmd, cmd_parts)
    }

    pub(super) fn emit_slot_breadcrumb(&self, slot: &mut CmdListSlot, label: &str) -> u32 {
        // Breadcrumb buffer is EXCLUSIVE; skip vkCmdFillBuffer on a dedicated transfer queue family.
        let skip_fill = slot.rendering_active
            || (slot.queue == QueueKind::Copy && self.device.has_dedicated_copy_queue());
        let id = self
            .device
            .emit_breadcrumb_for_cmd(slot.buf, slot.buf.as_raw(), skip_fill, label);
        slot.last_marker_id = id;
        id
    }

    pub(super) fn emit_op_breadcrumb(
        &self,
        slot: &mut CmdListSlot,
        op: crate::diag::OpKind,
        arg_va: u64,
        arg_off: u64,
        max_count: u32,
    ) {
        let id = self.emit_op_marker(slot, op);
        self.record_op_bound(slot, id, op, arg_va, arg_off, max_count);
    }

    pub(super) fn emit_op_marker(&self, slot: &mut CmdListSlot, op: crate::diag::OpKind) -> u32 {
        if !crate::diag::breadcrumbs_enabled() {
            return 0;
        }
        self.emit_slot_breadcrumb(slot, crate::diag::BoundSnap::op_label(op))
    }

    pub(super) fn record_op_bound(
        &self,
        slot: &CmdListSlot,
        id: u32,
        op: crate::diag::OpKind,
        arg_va: u64,
        arg_off: u64,
        max_count: u32,
    ) {
        if id == 0 {
            return;
        }
        let snap = crate::diag::BoundSnap {
            op,
            gfx_pso: slot.bound_gfx_handle.map_or(0, |p| p.index()),
            compute_pso: slot.bound_compute_handle.map_or(0, |p| p.index()),
            rt0: slot.render_targets.first().map_or(0, |(img, _)| img.raw()),
            rt_count: slot.render_targets.len().min(u8::MAX as usize) as u8,
            depth: slot.depth_target.as_ref().map_or(0, |(img, _)| img.raw()),
            extent: (
                slot.active_render_extent.width,
                slot.active_render_extent.height,
            ),
            // u8::MAX marks a list that has not pinned a descriptor frame set yet.
            frame_set: slot.frame_set.unwrap_or(u8::MAX),
            arg_va,
            arg_off,
            max_count,
        };
        self.device.diag.record_bound(id, snap);
    }

    pub(super) fn forbid_dedicated_copy_image_op(&self, queue: QueueKind, op: &str) -> bool {
        let forbidden = queue == QueueKind::Copy && self.device.has_dedicated_copy_queue();
        debug_assert!(
            !forbidden,
            "{op} on dedicated QueueKind::Copy violates SHARING_MODE_EXCLUSIVE image ownership"
        );
        if forbidden {
            self.warn_limited(format_args!(
                "skipping {op} on dedicated QueueKind::Copy: images are SHARING_MODE_EXCLUSIVE to graphics family"
            ));
        }
        forbidden
    }

    pub(super) fn pin_set0(&self, slot: &mut CmdListSlot) -> Set0Bind {
        if let Some(idx) = slot.frame_set {
            self.descriptors.set_for_index(idx)
        } else {
            let (idx, set0) = self.descriptors.pin_current_set();
            slot.frame_set = Some(idx);
            set0
        }
    }

    pub(super) fn is_submit_in_flight(&self, submit: Option<(FenceHandle, u64)>) -> bool {
        let Some((fence, value)) = submit else {
            return false;
        };
        if self.device.diag.is_device_lost() {
            return false;
        }
        self.device
            .fence_value_raw(fence)
            .is_some_and(|cur| cur < value)
    }

    pub(super) fn destroy_pool_bundle(&self, bundle: RecycledCmdPool) {
        if let Some((buf_id, _)) = bundle.dispatch_scratch {
            self.resources.destroy_buffer(buf_id);
        }
        if let Some(buf_id) = bundle.dispatch_budget {
            self.resources.destroy_buffer(buf_id);
        }
        unsafe {
            self.device.raw.destroy_command_pool(bundle.pool, None);
        }
    }

    pub(super) fn reap_deferred_retires(&self) {
        let (mut pending, mut pending_pipes) = {
            let mut cache = self.pool_cache.lock().unwrap_or_else(|e| e.into_inner());
            if cache.deferred.is_empty() && cache.deferred_pipelines.is_empty() {
                return;
            }
            (
                std::mem::take(&mut cache.deferred),
                std::mem::take(&mut cache.deferred_pipelines),
            )
        };
        let lost = self.device.diag.is_device_lost();
        let mut fence_vals: Vec<(FenceHandle, Option<u64>)> = Vec::new();
        let mut fence_in_flight = |fence: FenceHandle, value: u64| {
            if lost {
                return false;
            }
            let cur = if let Some(&(_, v)) = fence_vals.iter().find(|(f, _)| *f == fence) {
                v
            } else {
                let v = self.device.fence_value_raw(fence);
                fence_vals.push((fence, v));
                v
            };
            cur.is_some_and(|v| v < value)
        };
        let mut ready_pipes: Vec<vk::Pipeline> = Vec::new();
        let mut keep_pipes = VecDeque::new();
        while let Some((fence, value, pipes)) = pending_pipes.pop_front() {
            if fence_in_flight(fence, value) {
                keep_pipes.push_back((fence, value, pipes));
            } else {
                ready_pipes.extend(pipes);
            }
        }
        let mut ready = Vec::new();
        let mut keep = VecDeque::new();
        while let Some(item) = pending.pop_front() {
            if fence_in_flight(item.fence, item.value) {
                keep.push_back(item);
            } else {
                ready.push(item);
            }
        }
        if !keep.is_empty() || !keep_pipes.is_empty() {
            let mut cache = self.pool_cache.lock().unwrap_or_else(|e| e.into_inner());
            if cache.deferred.is_empty() {
                cache.deferred = keep;
            } else {
                while let Some(item) = keep.pop_back() {
                    cache.deferred.push_front(item);
                }
            }
            if cache.deferred_pipelines.is_empty() {
                cache.deferred_pipelines = keep_pipes;
            } else {
                while let Some(item) = keep_pipes.pop_back() {
                    cache.deferred_pipelines.push_front(item);
                }
            }
        }
        for p in ready_pipes {
            unsafe {
                self.device.raw.destroy_pipeline(p, None);
            }
        }
        if ready.is_empty() {
            return;
        }
        for item in &mut ready {
            if !lost && !item.recorded_taps.is_empty() {
                self.device.diag.inspect_completed_taps(&item.recorded_taps);
            }
            for buf_id in item.buffers.drain(..) {
                self.resources.destroy_buffer(buf_id);
            }
        }
        let mut overflow = Vec::new();
        {
            let mut cache = self.pool_cache.lock().unwrap_or_else(|e| e.into_inner());
            for item in ready {
                let bucket = &mut cache.free[queue_index(item.queue)];
                if bucket.len() < MAX_RECYCLED_CMD_POOLS {
                    bucket.push(item.bundle);
                } else {
                    overflow.push(item.bundle);
                }
            }
        }
        for bundle in overflow {
            self.destroy_pool_bundle(bundle);
        }
    }

    pub(super) fn acquire_cmd_pool(&self, queue: QueueKind) -> BackendResult<RecycledCmdPool> {
        let cached = {
            let mut cache = self.pool_cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.free[queue_index(queue)].pop()
        };
        if let Some(bundle) = cached {
            if let Err(e) = unsafe {
                self.device
                    .raw
                    .reset_command_pool(bundle.pool, vk::CommandPoolResetFlags::empty())
            } {
                self.destroy_pool_bundle(bundle);
                return Err(vk_err("reset_command_pool", e));
            }
            return Ok(bundle);
        }
        let family = self.device.queue(queue).family;
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { self.device.raw.create_command_pool(&pool_info, None) }
            .map_err(|e| vk_err("create_command_pool", e))?;
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let buf = match unsafe { self.device.raw.allocate_command_buffers(&alloc_info) } {
            Ok(bufs) => bufs[0],
            Err(e) => {
                unsafe { self.device.raw.destroy_command_pool(pool, None) };
                return Err(vk_err("allocate_command_buffers", e));
            }
        };
        Ok(RecycledCmdPool {
            pool,
            buf,
            dispatch_scratch: None,
            dispatch_budget: None,
        })
    }

    pub(super) fn recycle_or_destroy_pool(&self, queue: QueueKind, bundle: RecycledCmdPool) {
        let overflow = {
            let mut cache = self.pool_cache.lock().unwrap_or_else(|e| e.into_inner());
            let bucket = &mut cache.free[queue_index(queue)];
            if bucket.len() < MAX_RECYCLED_CMD_POOLS {
                bucket.push(bundle);
                None
            } else {
                Some(bundle)
            }
        };
        if let Some(old) = overflow {
            self.destroy_pool_bundle(old);
        }
    }

    pub(super) fn track_gfx_list_begin(&self, queue: QueueKind, h: CmdListHandle) {
        if queue != QueueKind::Graphics {
            return;
        }
        let mut tracker = self.unsubmitted_gfx.lock().unwrap_or_else(|e| e.into_inner());
        tracker.begin(cmd_parts(h), self.pipelines.lto_record_gen());
    }

    pub(super) fn untrack_gfx_list(&self, h: CmdListHandle) {
        self.unsubmitted_gfx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(cmd_parts(h));
    }

    pub(super) fn defer_retired_lto_pipelines(
        &self,
        lists: &[CmdListHandle],
        sig: Option<(FenceHandle, u64)>,
    ) {
        let retired = {
            let mut tracker = self.unsubmitted_gfx.lock().unwrap_or_else(|e| e.into_inner());
            for &h in lists {
                tracker.remove(cmd_parts(h));
            }
            if sig.is_none() {
                return;
            }
            self.pipelines.drain_retired_lto_up_to(tracker.safe_gen())
        };
        let Some((fence, value)) = sig else {
            return;
        };
        if !retired.is_empty() {
            self.pool_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .deferred_pipelines
                .push_back((fence, value, retired));
        }
    }

    pub(super) fn mark_lists_submitted(
        &self,
        lists: &[CmdListHandle],
        signals: &[(FenceHandle, u64)],
        fallback_sig: Option<(FenceHandle, u64)>,
    ) {
        let sig = signals.last().copied().or(fallback_sig);
        for &h in lists {
            if let Some(slot_arc) = self.get_slot(h) {
                let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(s) = sig {
                    slot.last_submit = Some(s);
                }
                if let Some(idx) = slot.frame_set.take() {
                    self.descriptors.release_pinned_set(idx, sig);
                }
                if !slot.written_queries.is_empty() || !slot.resolved_queries.is_empty() {
                    let written = std::mem::take(&mut slot.written_queries);
                    let resolved = std::mem::take(&mut slot.resolved_queries);
                    self.timing.mark_queries_submitted(&written, &resolved, sig);
                }
            }
        }
    }

    pub fn create_cmd_list(
        &self,
        queue: QueueKind,
        initially_open: bool,
    ) -> BackendResult<CmdListHandle> {
        let bundle = self.acquire_cmd_pool(queue)?;
        if initially_open {
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            if let Err(e) = unsafe { self.device.raw.begin_command_buffer(bundle.buf, &begin) } {
                self.recycle_or_destroy_pool(queue, bundle);
                return Err(vk_err("begin_command_buffer", e));
            }
        }
        let mut slot = CmdListSlot {
            queue,
            pool: bundle.pool,
            buf: bundle.buf,
            is_open: initially_open,
            rendering_active: false,
            active_render_extent: vk::Extent2D::default(),
            active_render_layers: 0,
            render_targets: Vec::with_capacity(8),
            depth_target: None,
            bound_gfx: None,
            bound_gfx_handle: None,
            bound_compute: None,
            bound_compute_handle: None,
            last_dyn_state: None,
            primitive_restart_enabled: None,
            bound_set0_gfx: Set0Bind::Unbound,
            bound_set0_compute: Set0Bind::Unbound,
            desc_buffers_bound: false,
            frame_set: None,
            gfx_push: PushConstantsGraphics::default(),
            compute_push: PushConstantsCompute::default(),
            gfx_push_dirty: true,
            compute_push_dirty: true,
            vertex_buffers: Vec::new(),
            index_buffer: None,
            index_buffer_bound: false,
            topology: PrimitiveTopology::TRIANGLELIST.0,
            blend_constants: [0.0; 4],
            stencil_ref: 0,
            depth_bounds: (0.0, 1.0),
            dyn_defaults_dirty: false,
            active_occlusion: None,
            viewports: Vec::new(),
            scissors: Vec::new(),
            vp_dirty: false,
            scissor_dirty: false,
            dispatch_scratch: bundle.dispatch_scratch,
            dispatch_scratch_cursor: 0,
            dispatch_budget: bundle.dispatch_budget,
            dispatch_budget_zeroed: false,
            retired_buffers: Vec::new(),
            written_queries: Vec::new(),
            resolved_queries: Vec::new(),
            last_submit: None,
            scratch_mem_barriers: Vec::new(),
            scratch_img_barriers: Vec::new(),
            scratch_buf_barriers: Vec::new(),
            cmd_scope: None,
            rp_scope: None,
            last_marker_id: 0,
            recorded_taps: Vec::new(),
        };
        if initially_open {
            self.emit_graphics_defaults(&mut slot);
            let label = queue_begin_label(slot.queue);
            self.emit_slot_breadcrumb(&mut slot, label);
            crate::prof::inc_cmd_bufs();
            slot.cmd_scope = self.prof.begin_cmdbuf_scope(slot.buf, slot.queue);
        }
        let handle = self
            .lists
            .insert(CmdListHandle::from_parts, Arc::new(Mutex::new(slot)));
        if initially_open {
            self.track_gfx_list_begin(queue, handle);
        }
        Ok(handle)
    }

    pub(super) fn apply_dynamic_graphics_state(&self, slot: &mut CmdListSlot, state: DynamicGraphicsState) {
        if slot.last_dyn_state == Some(state) {
            return;
        }
        let raw = &self.device.raw;
        let prev = slot.last_dyn_state;
        let (depth_clip, polygon_mode) = eds3_updates(prev.as_ref(), &state, self.device.eds3);
        unsafe {
            if let Some(ext) = self.device.ext_eds3.as_ref() {
                if let Some(enable) = depth_clip {
                    ext.cmd_set_depth_clip_enable(slot.buf, enable);
                }
                if let Some(mode) = polygon_mode {
                    ext.cmd_set_polygon_mode(slot.buf, mode);
                }
            }
            if prev.is_none_or(|p| p.cull_mode != state.cull_mode) {
                raw.cmd_set_cull_mode(slot.buf, state.cull_mode);
            }
            if prev.is_none_or(|p| p.front_face != state.front_face) {
                raw.cmd_set_front_face(slot.buf, state.front_face);
            }
            if prev.is_none_or(|p| p.depth_bias_enable != state.depth_bias_enable) {
                raw.cmd_set_depth_bias_enable(slot.buf, state.depth_bias_enable);
            }
            if prev.is_none_or(|p| {
                p.depth_bias_constant != state.depth_bias_constant
                    || p.depth_bias_clamp != state.depth_bias_clamp
                    || p.depth_bias_slope != state.depth_bias_slope
            }) {
                raw.cmd_set_depth_bias(
                    slot.buf,
                    state.depth_bias_constant,
                    state.depth_bias_clamp,
                    state.depth_bias_slope,
                );
            }
            if prev.is_none_or(|p| p.depth_test_enable != state.depth_test_enable) {
                raw.cmd_set_depth_test_enable(slot.buf, state.depth_test_enable);
            }
            if prev.is_none_or(|p| p.depth_write_enable != state.depth_write_enable) {
                raw.cmd_set_depth_write_enable(slot.buf, state.depth_write_enable);
            }
            if prev.is_none_or(|p| p.depth_compare_op != state.depth_compare_op) {
                raw.cmd_set_depth_compare_op(slot.buf, state.depth_compare_op);
            }
            if self.device.caps.depth_bounds
                && prev.is_none_or(|p| p.depth_bounds_test_enable != state.depth_bounds_test_enable)
            {
                raw.cmd_set_depth_bounds_test_enable(slot.buf, state.depth_bounds_test_enable);
            }
            if prev.is_none_or(|p| p.stencil_test_enable != state.stencil_test_enable) {
                raw.cmd_set_stencil_test_enable(slot.buf, state.stencil_test_enable);
            }
            if prev.is_none_or(|p| p.stencil_front != state.stencil_front) {
                raw.cmd_set_stencil_op(
                    slot.buf,
                    vk::StencilFaceFlags::FRONT,
                    state.stencil_front.fail_op,
                    state.stencil_front.pass_op,
                    state.stencil_front.depth_fail_op,
                    state.stencil_front.compare_op,
                );
            }
            if prev.is_none_or(|p| p.stencil_back != state.stencil_back) {
                raw.cmd_set_stencil_op(
                    slot.buf,
                    vk::StencilFaceFlags::BACK,
                    state.stencil_back.fail_op,
                    state.stencil_back.pass_op,
                    state.stencil_back.depth_fail_op,
                    state.stencil_back.compare_op,
                );
            }
            if prev.is_none_or(|p| p.stencil_compare_mask != state.stencil_compare_mask) {
                raw.cmd_set_stencil_compare_mask(
                    slot.buf,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    state.stencil_compare_mask,
                );
            }
            if prev.is_none_or(|p| p.stencil_write_mask != state.stencil_write_mask) {
                raw.cmd_set_stencil_write_mask(
                    slot.buf,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    state.stencil_write_mask,
                );
            }
        }
        slot.last_dyn_state = Some(state);
    }

    pub(super) fn emit_graphics_defaults(&self, slot: &mut CmdListSlot) {
        if slot.queue != QueueKind::Graphics {
            return;
        }
        unsafe {
            self.device
                .raw
                .cmd_set_blend_constants(slot.buf, &[0.0, 0.0, 0.0, 0.0]);
            self.device.raw.cmd_set_stencil_reference(
                slot.buf,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                0,
            );
            if self.device.caps.depth_bounds {
                self.device.raw.cmd_set_depth_bounds(slot.buf, 0.0, 1.0);
            }
            self.device
                .raw
                .cmd_set_primitive_topology(slot.buf, vk::PrimitiveTopology::TRIANGLE_LIST);
            self.device
                .raw
                .cmd_set_primitive_restart_enable(slot.buf, false);
        }
        slot.primitive_restart_enabled = Some(false);
        self.apply_dynamic_graphics_state(slot, DynamicGraphicsState::default());
    }

    pub fn open_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
        let slot_arc = self
            .get_slot(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.untrack_gfx_list(cmd);
        if let Some(idx) = slot.frame_set.take() {
            self.descriptors.release_pinned_set(idx, None);
        }
        if !slot.written_queries.is_empty() {
            let written = std::mem::take(&mut slot.written_queries);
            self.timing.cancel_written(&written);
        }
        if !slot.resolved_queries.is_empty() {
            let resolved = std::mem::take(&mut slot.resolved_queries);
            self.timing.cancel_resolved(&resolved);
        }
        if self.is_submit_in_flight(slot.last_submit) {
            let new_bundle = self.acquire_cmd_pool(slot.queue)?;
            let buffers: Vec<BufferId> = slot.retired_buffers.drain(..).collect();
            let recorded_taps = std::mem::take(&mut slot.recorded_taps);
            let old_bundle = RecycledCmdPool {
                pool: std::mem::replace(&mut slot.pool, new_bundle.pool),
                buf: std::mem::replace(&mut slot.buf, new_bundle.buf),
                dispatch_scratch: std::mem::replace(
                    &mut slot.dispatch_scratch,
                    new_bundle.dispatch_scratch,
                ),
                dispatch_budget: std::mem::replace(
                    &mut slot.dispatch_budget,
                    new_bundle.dispatch_budget,
                ),
            };
            if let Some((fence, value)) = slot.last_submit.take() {
                self.pool_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .deferred
                    .push_back(DeferredCmdRetire {
                        fence,
                        value,
                        queue: slot.queue,
                        bundle: old_bundle,
                        buffers,
                        recorded_taps,
                    });
            } else {
                for buf_id in buffers {
                    self.resources.destroy_buffer(buf_id);
                }
                self.recycle_or_destroy_pool(slot.queue, old_bundle);
            }
            slot.dispatch_scratch_cursor = 0;
        } else {
            if slot.last_submit.is_some()
                && !self.device.diag.is_device_lost()
                && !slot.recorded_taps.is_empty()
            {
                self.device.diag.inspect_completed_taps(&slot.recorded_taps);
            }
            slot.recorded_taps.clear();
            for old_buf in slot.retired_buffers.drain(..) {
                self.resources.destroy_buffer(old_buf);
            }
            slot.dispatch_scratch_cursor = 0;
            slot.last_submit = None;
            unsafe {
                self.device
                    .raw
                    .reset_command_pool(slot.pool, vk::CommandPoolResetFlags::empty())
                    .map_err(|e| vk_err("reset_command_pool", e))?;
            }
        }
        unsafe {
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .raw
                .begin_command_buffer(slot.buf, &begin)
                .map_err(|e| vk_err("begin_command_buffer", e))?;
        }
        slot.reset_state();
        slot.is_open = true;
        self.emit_graphics_defaults(&mut slot);
        let label = queue_begin_label(slot.queue);
        self.emit_slot_breadcrumb(&mut slot, label);
        crate::prof::inc_cmd_bufs();
        slot.cmd_scope = self.prof.begin_cmdbuf_scope(slot.buf, slot.queue);
        self.track_gfx_list_begin(slot.queue, cmd);
        Ok(())
    }

    pub fn close_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
        let slot_arc = self
            .get_slot(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if !slot.is_open {
            return Ok(());
        }
        self.end_rendering_slot(&mut slot);
        let label = queue_end_label(slot.queue);
        self.emit_slot_breadcrumb(&mut slot, label);
        if let Some(q_start) = slot.cmd_scope.take() {
            self.prof
                .end_cmdbuf_scope(slot.buf, slot.queue, Some(q_start));
        }
        unsafe {
            self.device
                .raw
                .end_command_buffer(slot.buf)
                .map_err(|e| vk_err("end_command_buffer", e))?;
        }
        slot.is_open = false;
        Ok(())
    }

    pub fn destroy_cmd_list(&self, cmd: CmdListHandle) {
        if let Some(slot_arc) = self.lists.remove(cmd, cmd_parts) {
            self.untrack_gfx_list(cmd);
            let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(idx) = slot.frame_set.take() {
                self.descriptors.release_pinned_set(idx, None);
            }
            if !slot.written_queries.is_empty() {
                let written = std::mem::take(&mut slot.written_queries);
                self.timing.cancel_written(&written);
            }
            if !slot.resolved_queries.is_empty() {
                let resolved = std::mem::take(&mut slot.resolved_queries);
                self.timing.cancel_resolved(&resolved);
            }
            slot.cmd_scope = None;
            slot.rp_scope = None;
            let bundle = RecycledCmdPool {
                pool: slot.pool,
                buf: slot.buf,
                dispatch_scratch: slot.dispatch_scratch.take(),
                dispatch_budget: slot.dispatch_budget.take(),
            };
            if self.is_submit_in_flight(slot.last_submit) {
                let buffers: Vec<BufferId> = slot.retired_buffers.drain(..).collect();
                let recorded_taps = std::mem::take(&mut slot.recorded_taps);
                if let Some((fence, value)) = slot.last_submit.take() {
                    self.pool_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .deferred
                        .push_back(DeferredCmdRetire {
                            fence,
                            value,
                            queue: slot.queue,
                            bundle,
                            buffers,
                            recorded_taps,
                        });
                } else {
                    for buf_id in buffers {
                        self.resources.destroy_buffer(buf_id);
                    }
                    self.recycle_or_destroy_pool(slot.queue, bundle);
                }
            } else {
                if slot.last_submit.is_some()
                    && !self.device.diag.is_device_lost()
                    && !slot.recorded_taps.is_empty()
                {
                    self.device.diag.inspect_completed_taps(&slot.recorded_taps);
                }
                slot.recorded_taps.clear();
                for old_buf in slot.retired_buffers.drain(..) {
                    self.resources.destroy_buffer(old_buf);
                }
                self.recycle_or_destroy_pool(slot.queue, bundle);
            }
        }
    }

    pub fn raw_cmd_buf(&self, cmd: CmdListHandle) -> Option<vk::CommandBuffer> {
        let slot_arc = self.get_slot(cmd)?;
        let slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        Some(slot.buf)
    }

    pub fn dispatch_scratch_buffers(
        &self,
        cmd: CmdListHandle,
    ) -> Option<(Option<BufferId>, Option<BufferId>)> {
        let slot_arc = self.get_slot(cmd)?;
        let slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        Some((
            slot.dispatch_scratch.map(|(id, _)| id),
            slot.dispatch_budget,
        ))
    }

    pub fn end_rendering_and_invalidate(&self, cmd: CmdListHandle) {
        if let Some(slot_arc) = self.get_slot(cmd) {
            let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
            self.end_rendering_slot(&mut slot);
            slot.invalidate_bindings();
        }
    }
}

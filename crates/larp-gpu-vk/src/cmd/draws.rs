use super::*;

impl CmdManager {
    pub fn cmd_set_descriptor_heaps(
        &self,
        cmd: CmdListHandle,
        _view_heap: Option<DescHeapHandle>,
        _sampler_heap: Option<DescHeapHandle>,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let set0 = self.pin_set0(&mut slot);
        if let Some(info) = slot.bound_gfx {
            if slot.bound_set0_gfx != set0 {
                unsafe {
                    self.device.raw.cmd_bind_descriptor_sets(
                        slot.buf,
                        vk::PipelineBindPoint::GRAPHICS,
                        info.layout,
                        0,
                        std::slice::from_ref(&set0),
                        &[],
                    );
                }
                slot.bound_set0_gfx = set0;
            }
        } else {
            slot.bound_set0_gfx = vk::DescriptorSet::null();
        }
        if let Some(info) = slot.bound_compute {
            if slot.bound_set0_compute != set0 {
                unsafe {
                    self.device.raw.cmd_bind_descriptor_sets(
                        slot.buf,
                        vk::PipelineBindPoint::COMPUTE,
                        info.layout,
                        0,
                        std::slice::from_ref(&set0),
                        &[],
                    );
                }
                slot.bound_set0_compute = set0;
            }
        } else {
            slot.bound_set0_compute = vk::DescriptorSet::null();
        }
    }

    pub fn cmd_set_root_constants(
        &self,
        cmd: CmdListHandle,
        compute: bool,
        param_idx: u32,
        values: &[u32],
        dest_offset: u32,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if compute {
            let start = dest_offset as usize;
            let len = values
                .len()
                .min(slot.compute_push.cs_user_data.len().saturating_sub(start));
            if len > 0 {
                let dst = &mut slot.compute_push.cs_user_data[start..start + len];
                let src = &values[..len];
                if dst != src {
                    dst.copy_from_slice(src);
                    slot.compute_push_dirty = true;
                }
            }
        } else {
            let dst = if param_idx == 0 {
                &mut slot.gfx_push.stage0_user_data
            } else {
                &mut slot.gfx_push.ps_user_data
            };
            let start = dest_offset as usize;
            let len = values.len().min(dst.len().saturating_sub(start));
            if len > 0 {
                let slice = &mut dst[start..start + len];
                let src = &values[..len];
                if slice != src {
                    slice.copy_from_slice(src);
                    slot.gfx_push_dirty = true;
                }
            }
        }
    }

    pub fn cmd_set_root_cbv(&self, cmd: CmdListHandle, compute: bool, param_idx: u32, gpu_va: u64) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if compute {
            let target = if param_idx == 0 {
                &mut slot.compute_push.globals_bda
            } else {
                &mut slot.compute_push.cs_root_bda
            };
            if *target != gpu_va {
                *target = gpu_va;
                slot.compute_push_dirty = true;
            }
        } else {
            let target = match param_idx {
                0 => &mut slot.gfx_push.globals_bda,
                1 => &mut slot.gfx_push.stage0_root_bda,
                _ => &mut slot.gfx_push.ps_root_bda,
            };
            if *target != gpu_va {
                *target = gpu_va;
                slot.gfx_push_dirty = true;
            }
        }
    }

    pub fn cmd_set_root_srv(&self, cmd: CmdListHandle, compute: bool, param_idx: u32, gpu_va: u64) {
        self.cmd_set_root_cbv(cmd, compute, param_idx, gpu_va);
    }

    pub fn cmd_set_root_uav(&self, cmd: CmdListHandle, compute: bool, param_idx: u32, gpu_va: u64) {
        self.cmd_set_root_cbv(cmd, compute, param_idx, gpu_va);
    }

    pub fn cmd_set_root_table(
        &self,
        cmd: CmdListHandle,
        compute: bool,
        param_idx: u32,
        _heap: DescHeapHandle,
        slot_idx: u32,
    ) {
        self.cmd_set_root_constants(cmd, compute, param_idx, &[slot_idx], 0);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_bind_draw_state(
        &self,
        cmd: CmdListHandle,
        compute: bool,
        pipeline: Option<PipelineId>,
        globals_bda: u64,
        root1_bda: u64,
        root2_bda: Option<u64>,
        ud0: Option<&[u32]>,
        ud1: Option<&[u32]>,
    ) {
        let pipeline_info =
            pipeline.and_then(|p| self.pipelines.get_pipeline(p).map(|info| (p, info)));
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((p, info)) = pipeline_info {
            self.bind_pipeline_in_slot(&mut slot, p, info);
        }
        if compute {
            if slot.compute_push.globals_bda != globals_bda {
                slot.compute_push.globals_bda = globals_bda;
                slot.compute_push_dirty = true;
            }
            if slot.compute_push.cs_root_bda != root1_bda {
                slot.compute_push.cs_root_bda = root1_bda;
                slot.compute_push_dirty = true;
            }
            if let Some(r2) = root2_bda
                && slot.compute_push.cs_root_bda != r2
            {
                slot.compute_push.cs_root_bda = r2;
                slot.compute_push_dirty = true;
            }
            if let Some(u0) = ud0 {
                let len = u0.len().min(slot.compute_push.cs_user_data.len());
                if len > 0 {
                    let dst = &mut slot.compute_push.cs_user_data[..len];
                    let src = &u0[..len];
                    if dst != src {
                        dst.copy_from_slice(src);
                        slot.compute_push_dirty = true;
                    }
                }
            }
            if let Some(u1) = ud1 {
                let len = u1.len().min(slot.compute_push.cs_user_data.len());
                if len > 0 {
                    let dst = &mut slot.compute_push.cs_user_data[..len];
                    let src = &u1[..len];
                    if dst != src {
                        dst.copy_from_slice(src);
                        slot.compute_push_dirty = true;
                    }
                }
            }
        } else {
            if slot.gfx_push.globals_bda != globals_bda {
                slot.gfx_push.globals_bda = globals_bda;
                slot.gfx_push_dirty = true;
            }
            if slot.gfx_push.stage0_root_bda != root1_bda {
                slot.gfx_push.stage0_root_bda = root1_bda;
                slot.gfx_push_dirty = true;
            }
            if let Some(r2) = root2_bda
                && slot.gfx_push.ps_root_bda != r2
            {
                slot.gfx_push.ps_root_bda = r2;
                slot.gfx_push_dirty = true;
            }
            if let Some(u0) = ud0 {
                let len = u0.len().min(slot.gfx_push.stage0_user_data.len());
                if len > 0 {
                    let dst = &mut slot.gfx_push.stage0_user_data[..len];
                    let src = &u0[..len];
                    if dst != src {
                        dst.copy_from_slice(src);
                        slot.gfx_push_dirty = true;
                    }
                }
            }
            if let Some(u1) = ud1 {
                let len = u1.len().min(slot.gfx_push.ps_user_data.len());
                if len > 0 {
                    let dst = &mut slot.gfx_push.ps_user_data[..len];
                    let src = &u1[..len];
                    if dst != src {
                        dst.copy_from_slice(src);
                        slot.gfx_push_dirty = true;
                    }
                }
            }
        }
    }

    pub(super) fn ensure_index_buffer_bound(&self, slot: &mut CmdListSlot) {
        if slot.index_buffer_bound {
            return;
        }
        let (dummy_buf, _) = self.resources.dummy_zero_buffer();
        if dummy_buf != vk::Buffer::null() {
            unsafe {
                self.device
                    .raw
                    .cmd_bind_index_buffer(slot.buf, dummy_buf, 0, vk::IndexType::UINT32);
            }
            slot.index_buffer_bound = true;
        }
    }

    pub fn cmd_set_vertex_buffers(
        &self,
        cmd: CmdListHandle,
        start_slot: u32,
        views: &[VertexBufferView],
    ) {
        if views.is_empty() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let end = start_slot as usize + views.len();
        if slot.vertex_buffers.len() < end {
            slot.vertex_buffers.resize(end, VertexBufferView::default());
        }
        let (dummy_buf, dummy_size) = self.resources.dummy_zero_buffer();
        const INLINE_VBS: usize = 16;
        if views.len() <= INLINE_VBS {
            let mut vk_bufs = [vk::Buffer::null(); INLINE_VBS];
            let mut offsets = [0 as vk::DeviceSize; INLINE_VBS];
            let mut sizes = [0 as vk::DeviceSize; INLINE_VBS];
            let mut strides = [0 as vk::DeviceSize; INLINE_VBS];
            for (i, &v) in views.iter().enumerate() {
                slot.vertex_buffers[start_slot as usize + i] = v;
                let (buf, off, size) = if v.buffer_location != 0 {
                    if let Some((b, o, rem)) = self.resources.resolve_buffer_va(v.buffer_location) {
                        (b, o, u64::from(v.size_in_bytes).min(rem).max(1))
                    } else {
                        (dummy_buf, 0, dummy_size)
                    }
                } else {
                    (dummy_buf, 0, dummy_size)
                };
                vk_bufs[i] = buf;
                offsets[i] = off;
                sizes[i] = size;
                strides[i] = u64::from(v.stride_in_bytes);
            }
            let n = views.len();
            unsafe {
                self.device.raw.cmd_bind_vertex_buffers2(
                    slot.buf,
                    start_slot,
                    &vk_bufs[..n],
                    &offsets[..n],
                    Some(&sizes[..n]),
                    Some(&strides[..n]),
                );
            }
        } else {
            let mut vk_bufs = Vec::with_capacity(views.len());
            let mut offsets = Vec::with_capacity(views.len());
            let mut sizes = Vec::with_capacity(views.len());
            let mut strides = Vec::with_capacity(views.len());
            for (i, &v) in views.iter().enumerate() {
                slot.vertex_buffers[start_slot as usize + i] = v;
                let (buf, off, size) = if v.buffer_location != 0 {
                    if let Some((b, o, rem)) = self.resources.resolve_buffer_va(v.buffer_location) {
                        (b, o, u64::from(v.size_in_bytes).min(rem).max(1))
                    } else {
                        (dummy_buf, 0, dummy_size)
                    }
                } else {
                    (dummy_buf, 0, dummy_size)
                };
                vk_bufs.push(buf);
                offsets.push(off);
                sizes.push(size);
                strides.push(u64::from(v.stride_in_bytes));
            }
            unsafe {
                self.device.raw.cmd_bind_vertex_buffers2(
                    slot.buf,
                    start_slot,
                    &vk_bufs,
                    &offsets,
                    Some(&sizes),
                    Some(&strides),
                );
            }
        }
    }

    pub fn cmd_set_index_buffer(&self, cmd: CmdListHandle, view: Option<IndexBufferView>) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        slot.index_buffer = view;
        if let Some(ib) = view {
            let idx_type = if ib.format == DxgiFormat::R16_UINT {
                vk::IndexType::UINT16
            } else {
                vk::IndexType::UINT32
            };
            let (dummy_buf, _) = self.resources.dummy_zero_buffer();
            let (buf, off) = if ib.buffer_location != 0 {
                self.resources
                    .resolve_buffer_va(ib.buffer_location)
                    .map_or((dummy_buf, 0), |(b, o, _)| (b, o))
            } else {
                (dummy_buf, 0)
            };
            if buf != vk::Buffer::null() {
                unsafe {
                    self.device
                        .raw
                        .cmd_bind_index_buffer(slot.buf, buf, off, idx_type);
                }
                slot.index_buffer_bound = true;
            }
        } else {
            slot.index_buffer_bound = false;
        }
        if let Some(g) = slot.bound_gfx
            && !g.is_mesh
        {
            let restart = should_enable_primitive_restart(&slot, g.strip_cut);
            if slot.primitive_restart_enabled != Some(restart) {
                unsafe {
                    self.device
                        .raw
                        .cmd_set_primitive_restart_enable(slot.buf, restart);
                }
                slot.primitive_restart_enabled = Some(restart);
            }
        }
    }

    pub fn cmd_draw_instanced(
        &self,
        cmd: CmdListHandle,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.ensure_rendering_slot(&mut slot);
        self.flush_gfx_push(&mut slot);
        crate::prof::inc_draws();
        slot.note_rp_draw();
        unsafe {
            self.device.raw.cmd_draw(
                slot.buf,
                vertex_count,
                instance_count,
                start_vertex,
                start_instance,
            );
        }
    }

    pub fn cmd_draw_indexed_instanced(
        &self,
        cmd: CmdListHandle,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.ensure_rendering_slot(&mut slot);
        self.ensure_index_buffer_bound(&mut slot);
        self.flush_gfx_push(&mut slot);
        crate::prof::inc_draws();
        slot.note_rp_draw();
        unsafe {
            self.device.raw.cmd_draw_indexed(
                slot.buf,
                index_count,
                instance_count,
                start_index,
                base_vertex,
                start_instance,
            );
        }
    }

    pub fn cmd_dispatch(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        self.flush_compute_push(&mut slot);
        crate::prof::inc_dispatches();
        let pso_raw = slot.bound_compute_handle.map_or(0, |p| p.index());
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        unsafe {
            self.device.raw.cmd_dispatch(slot.buf, x, y, z);
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::Compute,
            pso_raw,
            0,
        );
    }

    pub fn cmd_dispatch_mesh(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) {
        let Some(ext) = self.device.ext_mesh_shader.as_ref() else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.ensure_rendering_slot(&mut slot);
        self.flush_gfx_push(&mut slot);
        crate::prof::inc_mesh_draws();
        slot.note_rp_draw();
        unsafe {
            ext.cmd_draw_mesh_tasks(slot.buf, x, y, z);
        }
    }

    pub(super) fn emit_indirect_read_barrier_outside_pass(&self, slot: &mut CmdListSlot) {
        if !slot.rendering_active {
            self.emit_indirect_read_barrier(slot);
        }
    }

    pub(super) fn emit_indirect_read_barrier(&self, slot: &mut CmdListSlot) {
        self.end_rendering_slot(slot);
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(
                vk::PipelineStageFlags2::ALL_GRAPHICS
                    | vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::TRANSFER,
            )
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
            .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ);
        let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(slot.buf, &dep);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_indirect_tap(
        &self,
        slot: &mut CmdListSlot,
        kind: &'static str,
        buf: vk::Buffer,
        gpu_va: u64,
        buf_size: u64,
        offset: u64,
        max_count: u32,
        needs_src_barrier: bool,
    ) {
        if !crate::diag::breadcrumbs_enabled()
            || slot.rendering_active
            || slot.queue == QueueKind::Copy
        {
            return;
        }
        if offset.checked_add(12).is_none_or(|end| end > buf_size) {
            return;
        }
        let Some((tap_buf, tap_off, seq)) = self.device.diag.record_indirect_tap_tracked(
            slot.buf.as_raw(),
            slot.last_marker_id,
            kind,
            gpu_va,
            offset,
            max_count,
        ) else {
            return;
        };
        let raw = &self.device.raw;
        if needs_src_barrier {
            let src_to_copy = vk::BufferMemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::ALL_GRAPHICS
                        | vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::TRANSFER,
                )
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(buf)
                .offset(offset)
                .size(12);
            let dep = vk::DependencyInfo::default()
                .buffer_memory_barriers(std::slice::from_ref(&src_to_copy));
            unsafe {
                raw.cmd_pipeline_barrier2(slot.buf, &dep);
            }
        }
        let copy = vk::BufferCopy {
            src_offset: offset,
            dst_offset: tap_off,
            size: 12,
        };
        unsafe {
            raw.cmd_copy_buffer(slot.buf, buf, tap_buf, std::slice::from_ref(&copy));
        }
        slot.recorded_taps
            .push(((tap_off as usize) / crate::diag::INDIRECT_TAP_STRIDE, seq));
    }

    pub(super) fn clamp_indirect_args(
        &self,
        slot: &mut CmdListSlot,
        kind: u32,
        stride: u64,
        max_count: u32,
        arg_entry: &crate::resource::VkBufferEntry,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) -> Option<(vk::Buffer, u64)> {
        self.end_rendering_slot(slot);
        if arg_entry.gpu_va == 0 {
            return None;
        }
        let cva = match count_buf {
            Some((cbuf_id, coff)) => match self.resources.get_buffer(cbuf_id) {
                Some(entry) if entry.gpu_va != 0 => entry.gpu_va + coff,
                _ => return None,
            },
            None => 0,
        };
        let args_bytes = (u64::from(max_count) * stride).next_multiple_of(4);
        let need_bytes = args_bytes.max(4).next_multiple_of(64);
        let Some((scratch, scratch_off)) = self.ensure_dispatch_scratch(slot, need_bytes) else {
            tracing::warn!(
                kind,
                max_count,
                need_bytes,
                "skipping indirect clamp: scratch allocation failed"
            );
            return None;
        };
        let Some(budget) = self.ensure_dispatch_budget(slot) else {
            tracing::warn!(
                kind,
                max_count,
                "skipping indirect clamp: budget allocation failed"
            );
            return None;
        };
        if scratch.gpu_va == 0 || budget.gpu_va == 0 {
            self.warn_limited(format_args!(
                "skipping indirect clamp: zero internal GPU VA (scratch={:#x}, budget={:#x})",
                scratch.gpu_va, budget.gpu_va
            ));
            return None;
        }
        let params = IndirectClampParams {
            kind,
            stride: stride as u32,
            records: max_count,
            args_offset: 0,
            has_count: u32::from(count_buf.is_some()),
            count_offset: 0,
        };
        let mut pre_barriers = [vk::BufferMemoryBarrier2::default(); 2];
        let mut pre_count = 0usize;
        let tap_on = crate::diag::breadcrumbs_enabled();
        let (dst_stage, dst_access) = if tap_on {
            (
                vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::TRANSFER_READ,
            )
        } else {
            (
                vk::PipelineStageFlags2::DRAW_INDIRECT,
                vk::AccessFlags2::INDIRECT_COMMAND_READ,
            )
        };
        let comp_to_ind = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(scratch.buffer)
            .offset(scratch_off)
            .size(need_bytes);
        let (pre_tap_kind, post_tap_kind) = match kind {
            0 => (Some("clamp_draw_pre"), "clamp_draw_post"),
            1 => (Some("clamp_draw_indexed_pre"), "clamp_draw_indexed_post"),
            // Dispatch pre-clamp args are already tapped in cmd_execute_indirect as "dispatch_indirect".
            2 => (None, "clamp_dispatch_post"),
            _ => (Some("clamp_mesh_pre"), "clamp_mesh_post"),
        };
        if tap_on && let Some(pk) = pre_tap_kind {
            self.emit_indirect_tap(
                slot,
                pk,
                arg_entry.buffer,
                arg_entry.gpu_va,
                arg_entry.vk_size,
                arg_offset,
                max_count,
                true,
            );
        }
        let raw = &self.device.raw;
        crate::prof::inc_clamps_inline();
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        if !slot.dispatch_budget_zeroed {
            unsafe {
                raw.cmd_fill_buffer(slot.buf, budget.buffer, 0, 64, 0);
            }
            slot.dispatch_budget_zeroed = true;
            pre_barriers[pre_count] = vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(budget.buffer)
                .offset(0)
                .size(64);
            pre_count += 1;
        }
        if count_buf.is_some() {
            unsafe {
                raw.cmd_fill_buffer(slot.buf, scratch.buffer, scratch_off, need_bytes, 0);
            }
            pre_barriers[pre_count] = vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(scratch.buffer)
                .offset(scratch_off)
                .size(need_bytes);
            pre_count += 1;
        }
        if pre_count > 0 {
            unsafe {
                let dep1 = vk::DependencyInfo::default()
                    .buffer_memory_barriers(&pre_barriers[..pre_count]);
                raw.cmd_pipeline_barrier2(slot.buf, &dep1);
            }
        }
        self.shaders.dispatch_indirect_clamp(
            slot.buf,
            &params,
            arg_entry.gpu_va + arg_offset,
            cva,
            scratch.gpu_va + scratch_off,
            budget.gpu_va,
        );
        slot.gfx_push_dirty = true;
        slot.compute_push_dirty = true;
        unsafe {
            let dep2 = vk::DependencyInfo::default()
                .buffer_memory_barriers(std::slice::from_ref(&comp_to_ind));
            raw.cmd_pipeline_barrier2(slot.buf, &dep2);
        }
        if tap_on {
            self.emit_indirect_tap(
                slot,
                post_tap_kind,
                scratch.buffer,
                scratch.gpu_va,
                scratch.vk_size,
                scratch_off,
                max_count,
                false,
            );
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::ClampInline,
            0,
            max_count,
        );
        if let Some(info) = slot.bound_compute {
            let set0 = self.pin_set0(slot);
            unsafe {
                raw.cmd_bind_pipeline(slot.buf, vk::PipelineBindPoint::COMPUTE, info.pipeline);
                raw.cmd_bind_descriptor_sets(
                    slot.buf,
                    vk::PipelineBindPoint::COMPUTE,
                    info.layout,
                    0,
                    std::slice::from_ref(&set0),
                    &[],
                );
                if let Some(s1) = info.set1 {
                    raw.cmd_bind_descriptor_sets(
                        slot.buf,
                        vk::PipelineBindPoint::COMPUTE,
                        info.layout,
                        1,
                        std::slice::from_ref(&s1),
                        &[],
                    );
                }
            }
            slot.bound_set0_compute = set0;
        } else {
            slot.bound_set0_compute = vk::DescriptorSet::null();
        }
        Some((scratch.buffer, scratch_off))
    }
}

use larp_gpu_abi::{AccelStructBuild, RetilePassDesc};

use super::*;

impl CmdManager {
    pub fn cmd_clamp_indirect(
        &self,
        cmd: CmdListHandle,
        params: &IndirectClampParams,
        src_args_va: u64,
        count_va: u64,
        dst_args_va: u64,
        budget_va: u64,
    ) {
        let needs_count = (params.has_count & 1) != 0;
        if src_args_va == 0 || dst_args_va == 0 || budget_va == 0 || (needs_count && count_va == 0)
        {
            self.warn_limited(format_args!(
                "skipping cmd_clamp_indirect: zero GPU VA (src={src_args_va:#x}, count={count_va:#x}, dst={dst_args_va:#x}, budget={budget_va:#x}, has_count={:#x})",
                params.has_count
            ));
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        let pre_clamp = vk::MemoryBarrier2::default()
            .src_stage_mask(
                vk::PipelineStageFlags2::ALL_GRAPHICS
                    | vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::TRANSFER,
            )
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
        let pre_dep =
            vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&pre_clamp));
        crate::prof::inc_clamps_explicit();
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(slot.buf, &pre_dep);
        }
        self.shaders.dispatch_indirect_clamp(
            slot.buf,
            params,
            src_args_va,
            count_va,
            dst_args_va,
            budget_va,
        );
        let comp_to_ind = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(
                vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMPUTE_SHADER,
            )
            .dst_access_mask(
                vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::SHADER_READ,
            );
        let dep =
            vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&comp_to_ind));
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(slot.buf, &dep);
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::ClampExplicit,
            0,
            params.records,
        );
    }

    pub fn cmd_card_compare(&self, cmd: CmdListHandle, desc: &CardComparePassDesc) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders.dispatch_card_compare(slot.buf, desc);
    }

    pub fn cmd_card_fetch(&self, cmd: CmdListHandle, desc: &CardFetchPassDesc) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders.dispatch_card_fetch(slot.buf, desc);
    }

    pub fn cmd_retile(&self, cmd: CmdListHandle, desc: &RetilePassDesc) -> BackendResult<()> {
        let slot_arc = self
            .get_slot(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders.dispatch_retile(slot.buf, desc)
    }

    pub fn cmd_draw_depth_plane(
        &self,
        cmd: CmdListHandle,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
    ) {
        self.cmd_draw_depth_plane_sub(
            cmd,
            twin,
            depth,
            depth_format,
            sixteen_bit_steps,
            0,
            u32::MAX,
            0,
            u32::MAX,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_draw_depth_plane_sub(
        &self,
        cmd: CmdListHandle,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
        first_mip: u32,
        mip_count: u32,
        first_slice: u32,
        slice_count: u32,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.emit_op_breadcrumb(&mut slot, crate::diag::OpKind::DepthPlane, 0, 0, 0);
        self.shaders.draw_depth_plane_sub(
            slot.buf,
            &self.resources,
            twin,
            depth,
            depth_format,
            sixteen_bit_steps,
            first_mip,
            mip_count,
            first_slice,
            slice_count,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_present_plane(
        &self,
        cmd: CmdListHandle,
        back: ImageId,
        back_size: [u32; 2],
        back_format: DxgiFormat,
        src: ImageId,
        src_format: DxgiFormat,
        blend: bool,
        exposure_mul: f32,
        paper_white_nits: f32,
        flags: u32,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders.draw_present_plane(
            slot.buf,
            &self.resources,
            back,
            back_size,
            back_format,
            src,
            src_format,
            blend,
            exposure_mul,
            paper_white_nits,
            flags,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_nis_sharpen(
        &self,
        cmd: CmdListHandle,
        src: ImageId,
        dst: ImageId,
        format: DxgiFormat,
        config_words: &[u32; 28],
        width: u32,
        height: u32,
        hdr: bool,
    ) -> BackendResult<()> {
        let slot_arc = self
            .get_slot(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders.dispatch_nis_sharpen(
            slot.buf,
            &self.resources,
            src,
            dst,
            format,
            config_words,
            width,
            height,
            hdr,
        )
    }

    pub fn cmd_rt_decode_indices(
        &self,
        cmd: CmdListHandle,
        triangles: u32,
        swap: bool,
        bias: u32,
        src_va: u64,
        dst_va: u64,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders
            .dispatch_rt_decode_indices(slot.buf, triangles, swap, bias, src_va, dst_va);
    }

    pub fn cmd_rt_decode_positions(
        &self,
        cmd: CmdListHandle,
        vertices: u32,
        stride: u32,
        header_va: u64,
        src_va: u64,
        dst_va: u64,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders
            .dispatch_rt_decode_positions(slot.buf, vertices, stride, header_va, src_va, dst_va);
    }

    pub fn cmd_rt_build_instances(&self, cmd: CmdListHandle, params: &RtInstancesPassDesc) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders.dispatch_rt_build_instances(slot.buf, params);
    }

    pub fn cmd_rt_copy_triangles(&self, cmd: CmdListHandle, params: &RtTrianglesPassDesc) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders.dispatch_rt_copy_triangles(slot.buf, params);
    }

    pub fn cmd_rt_copy_pool(
        &self,
        cmd: CmdListHandle,
        dst_offset: u32,
        src_offset: u32,
        dwords: u32,
        pool_va: u64,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders
            .dispatch_rt_copy_pool(slot.buf, dst_offset, src_offset, dwords, pool_va);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_build_accel_struct(
        &self,
        cmd: CmdListHandle,
        dst: AccelStructHandle,
        src: Option<AccelStructHandle>,
        inputs: &AccelStructInputs,
        flags: u32,
        scratch_va: u64,
        postbuild: Option<(BufferId, u64)>,
    ) {
        let build = AccelStructBuild {
            dst,
            src,
            inputs,
            flags,
            scratch_va,
        };
        self.cmd_build_accel_structs(cmd, std::slice::from_ref(&build));
        if let Some((post_buf, post_offset)) = postbuild {
            self.cmd_write_accel_struct_compacted_sizes(cmd, &[dst], post_buf, post_offset);
        }
    }

    pub fn cmd_build_accel_structs(&self, cmd: CmdListHandle, builds: &[AccelStructBuild<'_>]) {
        if builds.is_empty() || self.device.ext_accel_struct.is_none() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        let mut as_kind = StampKind::BlasBuild;
        for build in builds {
            match build.inputs {
                AccelStructInputs::TopLevel { .. } => {
                    crate::prof::inc_tlas_builds();
                    as_kind = StampKind::TlasBuild;
                }
                AccelStructInputs::BottomLevel { .. } => crate::prof::inc_blas_builds(),
            }
        }
        let q_build = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        if crate::diag::breadcrumbs_enabled() {
            let dst_as_va = self.rt.accel_struct_gpu_address(builds[0].dst);
            self.emit_op_breadcrumb(&mut slot, crate::diag::OpKind::BuildAs, dst_as_va, 0, 0);
        }
        self.rt.cmd_build_accel_structs(slot.buf, builds);
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_build,
            as_kind,
            0,
            0,
        );
    }

    pub fn cmd_write_accel_struct_compacted_sizes(
        &self,
        cmd: CmdListHandle,
        accels: &[AccelStructHandle],
        dst: BufferId,
        dst_offset: u64,
    ) {
        if accels.is_empty() || self.device.ext_accel_struct.is_none() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        crate::prof::inc_as_queries();
        let q_qry = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        self.rt
            .cmd_write_accel_struct_compacted_sizes(slot.buf, accels, dst, dst_offset);
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_qry,
            StampKind::AsQuery,
            0,
            0,
        );
    }

    pub fn cmd_copy_accel_struct(
        &self,
        cmd: CmdListHandle,
        dst: AccelStructHandle,
        src: AccelStructHandle,
        mode: AccelStructCopyMode,
    ) {
        if self.device.ext_accel_struct.is_none() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        crate::prof::inc_as_copies();
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        self.rt.cmd_copy_accel_struct(slot.buf, dst, src, mode);
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::AsCopy,
            0,
            0,
        );
    }

    pub fn cmd_emit_accel_struct_postbuild_info(
        &self,
        cmd: CmdListHandle,
        accel: AccelStructHandle,
        kind: RtPostbuildInfoKind,
        dst: BufferId,
        dst_offset: u64,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        crate::prof::inc_as_queries();
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        self.rt
            .cmd_emit_accel_struct_postbuild_info(slot.buf, accel, kind, dst, dst_offset);
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::AsQuery,
            0,
            0,
        );
    }
    pub(super) fn ensure_dispatch_scratch(
        &self,
        slot: &mut CmdListSlot,
        need_bytes: u64,
    ) -> Option<(crate::resource::VkBufferEntry, u64)> {
        let off = slot.dispatch_scratch_cursor;
        if let Some((buf_id, cap)) = slot.dispatch_scratch
            && off.saturating_add(need_bytes) <= cap
            && let Some(entry) = self.resources.get_buffer(buf_id)
        {
            slot.dispatch_scratch_cursor = off + need_bytes;
            return Some((entry, off));
        }
        let alloc_bytes = off.saturating_add(need_bytes).max(4096).next_power_of_two();
        let new_id = self
            .resources
            .create_buffer_no_zero(MemoryKind::Card, MemoryPool::Copies, alloc_bytes, true, false)
            .ok()?;
        if let Some((old_id, _)) = slot.dispatch_scratch.replace((new_id, alloc_bytes)) {
            slot.retired_buffers.push(old_id);
        }
        slot.dispatch_scratch_cursor = need_bytes;
        self.resources.get_buffer(new_id).map(|e| (e, 0))
    }

    pub(super) fn ensure_dispatch_budget(
        &self,
        slot: &mut CmdListSlot,
    ) -> Option<crate::resource::VkBufferEntry> {
        if let Some(buf_id) = slot.dispatch_budget
            && let Some(entry) = self.resources.get_buffer(buf_id)
        {
            return Some(entry);
        }
        let new_id = self
            .resources
            .create_buffer_no_zero(MemoryKind::Card, MemoryPool::Copies, 64, true, false)
            .ok()?;
        slot.dispatch_budget = Some(new_id);
        slot.dispatch_budget_zeroed = false;
        self.resources.get_buffer(new_id)
    }
}

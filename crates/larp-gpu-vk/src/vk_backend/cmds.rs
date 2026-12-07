use super::*;

impl VulkanBackend {
    pub(super) fn cmd_clear_dsv_impl(
        &self,
        cmd: CmdListHandle,
        image: ImageId,
        desc: &DsvDesc,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: &[Rect],
    ) {
        self.cmd
            .cmd_clear_dsv(cmd, image, desc, flags, depth, stencil, rects);
    }

    pub(super) fn cmd_set_descriptor_heaps_impl(
        &self,
        cmd: CmdListHandle,
        view_heap: Option<DescHeapHandle>,
        sampler_heap: Option<DescHeapHandle>,
    ) {
        self.cmd
            .cmd_set_descriptor_heaps(cmd, view_heap, sampler_heap);
    }

    pub(super) fn cmd_set_root_constants_impl(
        &self,
        cmd: CmdListHandle,
        compute: bool,
        param_idx: u32,
        values: &[u32],
        dest_offset: u32,
    ) {
        self.cmd
            .cmd_set_root_constants(cmd, compute, param_idx, values, dest_offset);
    }

    pub(super) fn cmd_set_root_table_impl(
        &self,
        cmd: CmdListHandle,
        compute: bool,
        param_idx: u32,
        heap: DescHeapHandle,
        slot: u32,
    ) {
        self.cmd
            .cmd_set_root_table(cmd, compute, param_idx, heap, slot);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn cmd_bind_draw_state_impl(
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
        self.cmd.cmd_bind_draw_state(
            cmd,
            compute,
            pipeline,
            globals_bda,
            root1_bda,
            root2_bda,
            ud0,
            ud1,
        );
    }

    pub(super) fn cmd_draw_instanced_impl(
        &self,
        cmd: CmdListHandle,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) {
        self.cmd.cmd_draw_instanced(
            cmd,
            vertex_count,
            instance_count,
            start_vertex,
            start_instance,
        );
    }

    pub(super) fn cmd_draw_indexed_instanced_impl(
        &self,
        cmd: CmdListHandle,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) {
        self.cmd.cmd_draw_indexed_instanced(
            cmd,
            index_count,
            instance_count,
            start_index,
            base_vertex,
            start_instance,
        );
    }

    pub(super) fn cmd_execute_indirect_impl(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) {
        self.cmd
            .cmd_execute_indirect(cmd, sig, max_count, arg_buf, arg_offset, count_buf);
    }

    pub(super) fn cmd_execute_indirect_direct_impl(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) {
        self.cmd.cmd_execute_indirect_direct(
            cmd,
            sig,
            max_count,
            arg_buf,
            arg_offset,
            count_buf,
        );
    }

    pub(super) fn cmd_copy_buffer_region_impl(
        &self,
        cmd: CmdListHandle,
        dst: BufferId,
        dst_offset: u64,
        src: BufferId,
        src_offset: u64,
        bytes: u64,
    ) {
        self.cmd
            .cmd_copy_buffer_region(cmd, dst, dst_offset, src, src_offset, bytes);
    }

    pub(super) fn cmd_copy_texture_region_impl(
        &self,
        cmd: CmdListHandle,
        dst: &TextureCopyLocation,
        dst_xyz: [u32; 3],
        src: &TextureCopyLocation,
        src_box: Option<Box3d>,
    ) {
        self.cmd
            .cmd_copy_texture_region(cmd, dst, dst_xyz, src, src_box);
    }

    pub(super) fn cmd_resolve_subresource_impl(
        &self,
        cmd: CmdListHandle,
        dst: ImageId,
        dst_sub: u32,
        src: ImageId,
        src_sub: u32,
        format: DxgiFormat,
    ) {
        self.cmd
            .cmd_resolve_subresource(cmd, dst, dst_sub, src, src_sub, format);
    }

    pub(super) fn cmd_write_buffer_immediate_impl(
        &self,
        cmd: CmdListHandle,
        buffer: BufferId,
        offset: u64,
        value: u32,
        bottom_of_pipe: bool,
    ) {
        self.cmd
            .cmd_write_buffer_immediate(cmd, buffer, offset, value, bottom_of_pipe);
    }

    pub(super) fn cmd_resolve_query_data_impl(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        start: u32,
        count: u32,
        dst: BufferId,
        dst_offset: u64,
    ) {
        self.cmd
            .cmd_resolve_query_data(cmd, pool, kind, start, count, dst, dst_offset);
    }

    pub(super) fn cmd_clamp_indirect_impl(
        &self,
        cmd: CmdListHandle,
        params: &IndirectClampParams,
        src_args_va: u64,
        count_va: u64,
        dst_args_va: u64,
        budget_va: u64,
    ) {
        self.cmd
            .cmd_clamp_indirect(cmd, params, src_args_va, count_va, dst_args_va, budget_va);
    }

    pub(super) fn cmd_draw_depth_plane_impl(
        &self,
        cmd: CmdListHandle,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
    ) {
        self.cmd
            .cmd_draw_depth_plane(cmd, twin, depth, depth_format, sixteen_bit_steps);
    }

    pub(super) fn cmd_draw_depth_plane_sub_impl(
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
        self.cmd.cmd_draw_depth_plane_sub(
            cmd,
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

    pub(super) fn cmd_present_plane_impl(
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
        self.cmd.cmd_present_plane(
            cmd,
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

    pub(super) fn cmd_nis_sharpen_impl(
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
        self.cmd
            .cmd_nis_sharpen(cmd, src, dst, format, config_words, width, height, hdr)
    }

    pub(super) fn cmd_rt_decode_indices_impl(
        &self,
        cmd: CmdListHandle,
        triangles: u32,
        swap: bool,
        bias: u32,
        src_va: u64,
        dst_va: u64,
    ) {
        self.cmd
            .cmd_rt_decode_indices(cmd, triangles, swap, bias, src_va, dst_va);
    }

    pub(super) fn cmd_rt_decode_positions_impl(
        &self,
        cmd: CmdListHandle,
        vertices: u32,
        stride: u32,
        header_va: u64,
        src_va: u64,
        dst_va: u64,
    ) {
        self.cmd
            .cmd_rt_decode_positions(cmd, vertices, stride, header_va, src_va, dst_va);
    }

    pub(super) fn cmd_rt_copy_pool_impl(
        &self,
        cmd: CmdListHandle,
        dst_offset: u32,
        src_offset: u32,
        dwords: u32,
        pool_va: u64,
    ) {
        self.cmd
            .cmd_rt_copy_pool(cmd, dst_offset, src_offset, dwords, pool_va);
    }

    pub(super) fn cmd_build_accel_struct_impl(
        &self,
        cmd: CmdListHandle,
        dst: AccelStructHandle,
        src: Option<AccelStructHandle>,
        inputs: &AccelStructInputs,
        flags: u32,
        scratch_va: u64,
        postbuild: Option<(BufferId, u64)>,
    ) {
        self.cmd
            .cmd_build_accel_struct(cmd, dst, src, inputs, flags, scratch_va, postbuild);
    }

    pub(super) fn cmd_emit_accel_struct_postbuild_info_impl(
        &self,
        cmd: CmdListHandle,
        accel: AccelStructHandle,
        kind: RtPostbuildInfoKind,
        dst: BufferId,
        dst_offset: u64,
    ) {
        self.cmd
            .cmd_emit_accel_struct_postbuild_info(cmd, accel, kind, dst, dst_offset);
    }
}

use super::*;

impl InternalShaders {
    pub fn dispatch_indirect_clamp(
        &self,
        cmd: vk::CommandBuffer,
        params: &IndirectClampParams,
        src_args_va: u64,
        count_va: u64,
        dst_args_va: u64,
        budget_va: u64,
    ) {
        if params.records == 0 && (params.has_count & 8) == 0 {
            return;
        }
        let push = IndirectClampPush {
            src_args_va,
            count_va,
            dst_args_va,
            budget_va,
            kind: params.kind,
            stride: params.stride,
            records: params.records,
            args_offset: params.args_offset,
            has_count: params.has_count,
            count_offset: params.count_offset,
        };
        let groups = params.records.max(1).div_ceil(64);
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.indirect_clamp.pipeline,
            );
            raw.cmd_push_constants(
                cmd,
                self.indirect_clamp.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
        }
    }

    pub fn dispatch_card_compare(&self, cmd: vk::CommandBuffer, desc: &CardComparePassDesc) {
        if desc.pieces == 0 {
            return;
        }
        let push = CardComparePush {
            now_va: desc.now_va,
            hashes_va: desc.hashes_va,
            differs_va: desc.differs_va,
            first: desc.first,
            skew: desc.skew,
            size: desc.size,
            pieces: desc.pieces,
            out_at: desc.out_at,
            compare: desc.compare,
        };
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.card_compare.pipeline,
            );
            raw.cmd_push_constants(
                cmd,
                self.card_compare.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, desc.pieces, 1, 1);
        }
    }

    pub fn dispatch_card_fetch(&self, cmd: vk::CommandBuffer, desc: &CardFetchPassDesc) {
        if desc.pieces == 0 || desc.groups == 0 {
            return;
        }
        let push = CardFetchPush {
            now_va: desc.now_va,
            differs_va: desc.differs_va,
            table_va: desc.table_va,
            fetched_va: desc.fetched_va,
            first: desc.first,
            skew: desc.skew,
            size: desc.size,
            pieces: desc.pieces,
            out_at: desc.out_at,
            landed: desc.landed,
            slots: desc.slots,
            groups: desc.groups,
        };
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.card_fetch.pipeline,
            );
            raw.cmd_push_constants(
                cmd,
                self.card_fetch.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, desc.groups, 1, 1);
        }
    }

    pub fn dispatch_rt_decode_indices(
        &self,
        cmd: vk::CommandBuffer,
        triangles: u32,
        swap: bool,
        bias: u32,
        src_va: u64,
        dst_va: u64,
    ) {
        if triangles == 0 {
            return;
        }
        let push = RtDecodeIndicesPush {
            src_va,
            dst_va,
            triangles,
            swap: u32::from(swap),
            bias,
            unused: 0,
        };
        let pairs = triangles.div_ceil(2);
        let groups = pairs.div_ceil(64);
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.rt_decode_indices.pipeline,
            );
            raw.cmd_push_constants(
                cmd,
                self.rt_decode_indices.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
        }
    }

    pub fn dispatch_rt_decode_positions(
        &self,
        cmd: vk::CommandBuffer,
        vertices: u32,
        stride: u32,
        header_va: u64,
        src_va: u64,
        dst_va: u64,
    ) {
        if vertices == 0 {
            return;
        }
        let push = RtDecodePositionsPush {
            header_va,
            src_va,
            dst_va,
            vertices,
            stride,
        };
        let groups = vertices.div_ceil(64);
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.rt_decode_positions.pipeline,
            );
            raw.cmd_push_constants(
                cmd,
                self.rt_decode_positions.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
        }
    }

    pub fn dispatch_rt_build_instances(
        &self,
        cmd: vk::CommandBuffer,
        params: &RtInstancesPassDesc,
    ) {
        if params.count == 0 {
            return;
        }
        let push = RtBuildInstancesPush {
            src_va: params.src_va,
            table_va: params.table_va,
            copies_va: params.copies_va,
            out_va: params.out_va,
            misses_va: params.misses_va,
            array_va: params.array_va,
            count: params.count,
            entries: params.entries,
            bias: params.bias,
            unused: 0,
        };
        let groups = params.count.div_ceil(64);
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.rt_build_instances.pipeline,
            );
            raw.cmd_push_constants(
                cmd,
                self.rt_build_instances.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
        }
    }

    pub fn dispatch_rt_copy_triangles(&self, cmd: vk::CommandBuffer, params: &RtTrianglesPassDesc) {
        if params.triangles == 0 && params.geometries == 0 {
            return;
        }
        let groups = if params.threads > 0 {
            params.threads.div_ceil(64).clamp(1, RT_MAX_GROUPS)
        } else {
            params.triangles.max(1).div_ceil(64).clamp(1, RT_MAX_GROUPS)
        };
        let push = RtCopyTrianglesPush {
            vb_va: params.vb_va,
            ib_va: params.ib_va,
            tf_va: params.tf_va,
            out_va: params.out_va,
            triangles: params.triangles,
            first: params.first,
            geometry: params.geometry,
            geometries: params.geometries,
            format: params.format,
            stride: params.stride,
            vertices: params.vertices,
            vbias: params.vbias,
            index_size: params.index_size,
            ibias: params.ibias,
            transform: params.transform,
            tbias: params.tbias,
            threads: groups * 64,
            unused: 0,
        };
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.rt_copy_triangles.pipeline,
            );
            raw.cmd_push_constants(
                cmd,
                self.rt_copy_triangles.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
        }
    }

    pub fn dispatch_rt_copy_pool(
        &self,
        cmd: vk::CommandBuffer,
        dst_offset: u32,
        src_offset: u32,
        dwords: u32,
        pool_va: u64,
    ) {
        if dwords == 0 {
            return;
        }
        let groups = dwords.div_ceil(64).clamp(1, RT_MAX_GROUPS);
        let push = RtCopyPoolPush {
            pool_va,
            dst_offset,
            src_offset,
            dwords,
            threads: groups * 64,
        };
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.rt_copy_pool.pipeline,
            );
            raw.cmd_push_constants(
                cmd,
                self.rt_copy_pool.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
        }
    }
}

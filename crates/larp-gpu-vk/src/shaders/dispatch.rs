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

    pub(crate) fn dispatch_retile(
        &self,
        cmd: vk::CommandBuffer,
        desc: &RetilePassDesc,
    ) -> BackendResult<()> {
        if desc.width == 0 || desc.height == 0 || desc.depth == 0 {
            return Ok(());
        }
        let linear = desc.linear != 0;
        if desc.src_va == 0 || desc.dst_va == 0 || (!linear && desc.lut_va == 0) {
            return Err(BackendError::InvalidArgument(
                "retile: zero src/dst/lut GPU VA".into(),
            ));
        }
        if desc.src_va % 4 != 0 || desc.dst_va % 4 != 0 || (!linear && desc.lut_va % 4 != 0) {
            return Err(BackendError::InvalidArgument(
                "retile: GPU VA not 4-byte aligned".into(),
            ));
        }
        if !matches!(desc.element_bytes, 1 | 2 | 4 | 8 | 16) {
            return Err(BackendError::InvalidArgument(format!(
                "retile: unsupported element_bytes {}",
                desc.element_bytes
            )));
        }
        let elem_align = desc.element_bytes.min(4);
        if desc.base % elem_align != 0 || (desc.depth > 1 && desc.slab_bytes % elem_align != 0) {
            return Err(BackendError::InvalidArgument(
                "retile: base or slab_bytes not aligned to element size".into(),
            ));
        }
        if desc.align_log2 >= 64 || desc.block_log2.iter().any(|&b| b >= 32) {
            return Err(BackendError::InvalidArgument(
                "retile: shift amount out of range".into(),
            ));
        }
        if desc.row_pitch % 4 != 0 || (desc.depth > 1 && desc.depth_pitch % 4 != 0) {
            return Err(BackendError::InvalidArgument(
                "retile: row/depth pitch not 4-byte aligned".into(),
            ));
        }
        if u64::from(desc.row_pitch) < u64::from(desc.width) * u64::from(desc.element_bytes) {
            return Err(BackendError::InvalidArgument(
                "retile: row_pitch smaller than width * element_bytes".into(),
            ));
        }
        if desc.depth > 1
            && u64::from(desc.depth_pitch) < u64::from(desc.row_pitch) * u64::from(desc.height)
        {
            return Err(BackendError::InvalidArgument(
                "retile: depth_pitch smaller than row_pitch * height".into(),
            ));
        }
        let items = if desc.element_bytes >= 4 {
            desc.width
        } else {
            desc.width.saturating_mul(desc.element_bytes).div_ceil(4)
        };
        let gx = items.div_ceil(64);
        let gy = desc.height;
        let gz = desc.depth;
        if gx > RT_MAX_GROUPS || gy > RT_MAX_GROUPS || gz > RT_MAX_GROUPS {
            return Err(BackendError::InvalidArgument(format!(
                "retile: dispatch {gx}x{gy}x{gz} exceeds group limit"
            )));
        }
        let push = RetilePush {
            src_va: desc.src_va,
            dst_va: desc.dst_va,
            lut_va: desc.lut_va,
            element_bytes: desc.element_bytes,
            width: desc.width,
            height: desc.height,
            depth: desc.depth,
            row_pitch: desc.row_pitch,
            depth_pitch: desc.depth_pitch,
            base: desc.base,
            slab_bytes: desc.slab_bytes,
            pitch_blocks: desc.pitch_blocks,
            align_log2: desc.align_log2,
            bl0: desc.block_log2[0],
            bl1: desc.block_log2[1],
            bl2: desc.block_log2[2],
            tail0: desc.tail[0],
            tail1: desc.tail[1],
            tail2: desc.tail[2],
            thick: desc.thick,
            linear: desc.linear,
        };
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.retile.pipeline);
            raw.cmd_push_constants(
                cmd,
                self.retile.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, gx, gy, gz);
        }
        Ok(())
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

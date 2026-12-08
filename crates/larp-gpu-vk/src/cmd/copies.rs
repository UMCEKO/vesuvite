use super::*;
use crate::shaders::{
    DepthExtractRegion, depth_extract_eligible, inc_staged_depth_extract_fallbacks,
    is_depth_extract_pair,
};

impl CmdManager {
    pub fn cmd_copy_buffer_region(
        &self,
        cmd: CmdListHandle,
        dst: BufferId,
        dst_offset: u64,
        src: BufferId,
        src_offset: u64,
        bytes: u64,
    ) {
        if bytes == 0 {
            return;
        }
        let region = CopyBufferRegion {
            dst_offset,
            src_offset,
            size: bytes,
        };
        self.cmd_copy_buffer_regions(cmd, dst, src, std::slice::from_ref(&region));
    }

    pub fn cmd_copy_buffer_regions(
        &self,
        cmd: CmdListHandle,
        dst: BufferId,
        src: BufferId,
        regions: &[CopyBufferRegion],
    ) {
        if regions.is_empty() {
            return;
        }
        const INLINE_REGIONS: usize = 32;
        let mut stack_regions = [vk::BufferCopy::default(); INLINE_REGIONS];
        let mut heap_regions = Vec::new();
        let mut stack_len = 0usize;
        let mut total_bytes = 0u64;
        if regions.len() <= INLINE_REGIONS {
            for r in regions {
                if r.size == 0 {
                    continue;
                }
                stack_regions[stack_len] = vk::BufferCopy {
                    src_offset: r.src_offset,
                    dst_offset: r.dst_offset,
                    size: r.size,
                };
                stack_len += 1;
                total_bytes = total_bytes.saturating_add(r.size);
            }
            if stack_len == 0 {
                return;
            }
        } else {
            heap_regions.reserve(regions.len());
            for r in regions {
                if r.size == 0 {
                    continue;
                }
                heap_regions.push(vk::BufferCopy {
                    src_offset: r.src_offset,
                    dst_offset: r.dst_offset,
                    size: r.size,
                });
                total_bytes = total_bytes.saturating_add(r.size);
            }
            if heap_regions.is_empty() {
                return;
            }
        }
        let vk_regions: &[vk::BufferCopy] = if regions.len() <= INLINE_REGIONS {
            &stack_regions[..stack_len]
        } else {
            heap_regions.as_slice()
        };
        let (Some(d), Some(s)) = (
            self.resources.get_buffer(dst),
            self.resources.get_buffer(src),
        ) else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        crate::prof::inc_buf_copies();
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        unsafe {
            self.device
                .raw
                .cmd_copy_buffer(slot.buf, s.buffer, d.buffer, vk_regions);
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::CopyBuf,
            0,
            total_bytes.min(u64::from(u32::MAX)) as u32,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn try_depth_extract(
        &self,
        slot: &mut CmdListSlot,
        src: ImageId,
        s: &VkImageEntry,
        s_aspect: vk::ImageAspectFlags,
        dst: ImageId,
        d: &VkImageEntry,
        d_aspect: vk::ImageAspectFlags,
        regions: &[DepthExtractRegion],
        stamp_arg: u32,
    ) -> bool {
        if !self.shaders.has_depth_extract_pipeline(d.vk_format) {
            return false;
        }
        let max_fb = [self.max_framebuffer_width, self.max_framebuffer_height];
        let graphics_queue = slot.queue == QueueKind::Graphics;
        if !depth_extract_eligible(s, d, s_aspect, d_aspect, graphics_queue, max_fb, regions) {
            return false;
        }
        let Some(plan) = self
            .shaders
            .prepare_depth_extract(&self.resources, src, dst, regions)
        else {
            return false;
        };
        crate::prof::inc_img_copies();
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        let prev_gfx = slot.bound_gfx.zip(slot.bound_gfx_handle);
        self.shaders.record_depth_extract(slot.buf, &plan);
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::CopyImg,
            0,
            stamp_arg,
        );
        slot.bound_gfx = None;
        slot.bound_gfx_handle = None;
        slot.bound_set0_gfx = vk::DescriptorSet::null();
        slot.last_dyn_state = None;
        slot.primitive_restart_enabled = None;
        slot.gfx_push_dirty = true;
        slot.vp_dirty = true;
        slot.scissor_dirty = true;
        slot.dyn_defaults_dirty = true;
        if let Some((info, handle)) = prev_gfx {
            self.bind_pipeline_in_slot(slot, handle, info);
        }
        true
    }

    pub(super) fn copy_image_via_staging(
        &self,
        slot: &mut CmdListSlot,
        src_img: vk::Image,
        dst: &VkImageEntry,
        src_regions: &[vk::BufferImageCopy],
        dst_regions: &[vk::BufferImageCopy],
        staging_bytes: u64,
    ) {
        let Ok(staging_id) = self.resources.create_buffer_no_zero(
            MemoryKind::Card,
            MemoryPool::Copies,
            staging_bytes.max(16),
            false,
            false,
        ) else {
            return;
        };
        let Some(staging) = self.resources.get_buffer(staging_id) else {
            self.resources.destroy_buffer(staging_id);
            return;
        };
        slot.retired_buffers.push(staging_id);
        let mid_barrier = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(staging.buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        let mid_dep = vk::DependencyInfo::default()
            .buffer_memory_barriers(std::slice::from_ref(&mid_barrier));
        let post_barrier = post_image_copy_barrier(
            dst.image,
            vk::ImageSubresourceRange {
                aspect_mask: dst.aspect,
                base_mip_level: 0,
                level_count: dst.mip_levels,
                base_array_layer: 0,
                layer_count: dst.array_layers,
            },
            slot.queue == QueueKind::Copy,
        );
        let post_dep = vk::DependencyInfo::default()
            .image_memory_barriers(std::slice::from_ref(&post_barrier));
        unsafe {
            self.device.raw.cmd_copy_image_to_buffer(
                slot.buf,
                src_img,
                vk::ImageLayout::GENERAL,
                staging.buffer,
                src_regions,
            );
            self.device.raw.cmd_pipeline_barrier2(slot.buf, &mid_dep);
            self.device.raw.cmd_copy_buffer_to_image(
                slot.buf,
                staging.buffer,
                dst.image,
                vk::ImageLayout::GENERAL,
                dst_regions,
            );
            self.device.raw.cmd_pipeline_barrier2(slot.buf, &post_dep);
        }
    }

    pub fn cmd_copy_image_whole(&self, cmd: CmdListHandle, dst: ImageId, src: ImageId) {
        let (Some(d), Some(s)) = (self.resources.get_image(dst), self.resources.get_image(src))
        else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if self.forbid_dedicated_copy_image_op(slot.queue, "cmd_copy_image_whole") {
            return;
        }
        self.end_rendering_slot(&mut slot);
        let mips = d.mip_levels.min(s.mip_levels).max(1);
        let is_3d = s.desc.dimension == 4;
        let layers = d.array_layers.min(s.array_layers).max(1);
        let common_aspect = d.aspect & s.aspect;
        let ds_fmt_mismatch = (d.aspect | s.aspect)
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
            && d.vk_format != s.vk_format;
        if common_aspect.is_empty() || ds_fmt_mismatch {
            let src_aspect = if s.aspect.contains(vk::ImageAspectFlags::DEPTH) {
                vk::ImageAspectFlags::DEPTH
            } else if s.aspect.contains(vk::ImageAspectFlags::STENCIL) {
                vk::ImageAspectFlags::STENCIL
            } else {
                vk::ImageAspectFlags::COLOR
            };
            let dst_aspect = if d.aspect.contains(vk::ImageAspectFlags::DEPTH) {
                vk::ImageAspectFlags::DEPTH
            } else if d.aspect.contains(vk::ImageAspectFlags::STENCIL) {
                vk::ImageAspectFlags::STENCIL
            } else {
                vk::ImageAspectFlags::COLOR
            };
            let dims_valid = s.desc.dimension == d.desc.dimension
                && s.desc.sample_desc.count == d.desc.sample_desc.count
                && d.desc.width >= s.desc.width
                && d.desc.height >= s.desc.height
                && (!is_3d || d.desc.depth_or_array_size >= s.desc.depth_or_array_size);
            if self.device.has_maintenance8
                && slot.queue == QueueKind::Graphics
                && dims_valid
                && is_maintenance8_depth_color_compatible(
                    s.vk_format,
                    d.vk_format,
                    src_aspect,
                    dst_aspect,
                )
            {
                let mut regions = Vec::with_capacity(mips as usize);
                for mip in 0..mips {
                    let w = ((s.desc.width as u32) >> mip).max(1);
                    let h = (s.desc.height >> mip).max(1);
                    let depth = if is_3d {
                        (u32::from(s.desc.depth_or_array_size) >> mip).max(1)
                    } else {
                        1
                    };
                    regions.push(vk::ImageCopy {
                        src_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: src_aspect,
                            mip_level: mip,
                            base_array_layer: 0,
                            layer_count: layers,
                        },
                        src_offset: vk::Offset3D::default(),
                        dst_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: dst_aspect,
                            mip_level: mip,
                            base_array_layer: 0,
                            layer_count: layers,
                        },
                        dst_offset: vk::Offset3D::default(),
                        extent: vk::Extent3D {
                            width: w,
                            height: h,
                            depth,
                        },
                    });
                }
                crate::prof::inc_img_copies();
                let q_start = self
                    .prof
                    .begin_scope(slot.buf, slot.queue, slot.rendering_active);
                unsafe {
                    self.device.raw.cmd_copy_image(
                        slot.buf,
                        s.image,
                        vk::ImageLayout::GENERAL,
                        d.image,
                        vk::ImageLayout::GENERAL,
                        &regions,
                    );
                    let post = post_image_copy_barrier(
                        d.image,
                        vk::ImageSubresourceRange {
                            aspect_mask: dst_aspect,
                            base_mip_level: 0,
                            level_count: mips,
                            base_array_layer: 0,
                            layer_count: layers,
                        },
                        slot.queue == QueueKind::Copy,
                    );
                    let dep = vk::DependencyInfo::default()
                        .image_memory_barriers(std::slice::from_ref(&post));
                    self.device.raw.cmd_pipeline_barrier2(slot.buf, &dep);
                }
                self.prof.end_scope(
                    slot.buf,
                    slot.queue,
                    slot.rendering_active,
                    q_start,
                    StampKind::CopyImg,
                    0,
                    mips,
                );
                return;
            }
            if dims_valid
                && self.shaders.has_depth_extract_pipeline(d.vk_format)
                && is_depth_extract_pair(s.vk_format, d.vk_format)
            {
                let regions =
                    DepthExtractRegion::whole_mips(s.desc.width, s.desc.height, mips, layers);
                if self.try_depth_extract(
                    &mut slot, src, &s, src_aspect, dst, &d, dst_aspect, &regions, mips,
                ) {
                    return;
                }
            }
            let bpp = depth_color_copy_bpp(s.vk_format, d.vk_format, src_aspect, dst_aspect);
            let mut src_regions = Vec::with_capacity(mips as usize);
            let mut dst_regions = Vec::with_capacity(mips as usize);
            let mut cursor = 0u64;
            for mip in 0..mips {
                let w = ((s.desc.width as u32) >> mip).max(1);
                let h = (s.desc.height >> mip).max(1);
                let depth = if is_3d {
                    (u32::from(s.desc.depth_or_array_size) >> mip).max(1)
                } else {
                    1
                };
                let offset = (cursor + 15) & !15;
                let bytes = u64::from(w) * u64::from(h) * u64::from(depth) * u64::from(layers) * bpp;
                let extent = vk::Extent3D {
                    width: w,
                    height: h,
                    depth,
                };
                src_regions.push(vk::BufferImageCopy {
                    buffer_offset: offset,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: src_aspect,
                        mip_level: mip,
                        base_array_layer: 0,
                        layer_count: layers,
                    },
                    image_offset: vk::Offset3D::default(),
                    image_extent: extent,
                });
                dst_regions.push(vk::BufferImageCopy {
                    buffer_offset: offset,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: dst_aspect,
                        mip_level: mip,
                        base_array_layer: 0,
                        layer_count: layers,
                    },
                    image_offset: vk::Offset3D::default(),
                    image_extent: extent,
                });
                cursor = offset + bytes;
            }
            crate::prof::inc_img_copies();
            crate::prof::inc_img_copies_staged();
            log_staged_image_copy_once(&StagedCopySig {
                src_fmt: s.vk_format,
                dst_fmt: d.vk_format,
                src_aspect,
                dst_aspect,
                width: s.desc.width as u32,
                height: s.desc.height,
                sample_count: s.desc.sample_desc.count,
                queue: slot.queue,
                dims_valid,
            });
            let q_start = self
                .prof
                .begin_scope(slot.buf, slot.queue, slot.rendering_active);
            if is_depth_extract_pair(s.vk_format, d.vk_format)
                && src_aspect == vk::ImageAspectFlags::DEPTH
                && dst_aspect == vk::ImageAspectFlags::DEPTH
            {
                inc_staged_depth_extract_fallbacks();
            }
            self.copy_image_via_staging(
                &mut slot,
                s.image,
                &d,
                &src_regions,
                &dst_regions,
                cursor,
            );
            self.prof.end_scope(
                slot.buf,
                slot.queue,
                slot.rendering_active,
                q_start,
                StampKind::CopyImg,
                0,
                mips,
            );
            return;
        }
        let mut regions = Vec::with_capacity(mips as usize);
        for mip in 0..mips {
            let w = ((s.desc.width as u32) >> mip).max(1);
            let h = (s.desc.height >> mip).max(1);
            let depth = if is_3d {
                (u32::from(s.desc.depth_or_array_size) >> mip).max(1)
            } else {
                1
            };
            regions.push(vk::ImageCopy {
                src_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: common_aspect,
                    mip_level: mip,
                    base_array_layer: 0,
                    layer_count: layers,
                },
                src_offset: vk::Offset3D::default(),
                dst_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: common_aspect,
                    mip_level: mip,
                    base_array_layer: 0,
                    layer_count: layers,
                },
                dst_offset: vk::Offset3D::default(),
                extent: vk::Extent3D {
                    width: w,
                    height: h,
                    depth,
                },
            });
        }
        crate::prof::inc_img_copies();
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        unsafe {
            self.device.raw.cmd_copy_image(
                slot.buf,
                s.image,
                vk::ImageLayout::GENERAL,
                d.image,
                vk::ImageLayout::GENERAL,
                &regions,
            );
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::CopyImg,
            0,
            mips,
        );
    }

    pub fn cmd_copy_buffer_whole(&self, cmd: CmdListHandle, dst: BufferId, src: BufferId) {
        let (Some(d), Some(s)) = (
            self.resources.get_buffer(dst),
            self.resources.get_buffer(src),
        ) else {
            return;
        };
        let bytes = d.desc.width.min(s.desc.width);
        self.cmd_copy_buffer_region(cmd, dst, 0, src, 0, bytes);
    }

    pub fn cmd_copy_texture_region(
        &self,
        cmd: CmdListHandle,
        dst: &TextureCopyLocation,
        dst_xyz: [u32; 3],
        src: &TextureCopyLocation,
        src_box: Option<Box3d>,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if self.forbid_dedicated_copy_image_op(slot.queue, "cmd_copy_texture_region") {
            return;
        }
        self.end_rendering_slot(&mut slot);
        match (*dst, *src) {
            (
                TextureCopyLocation::SubresourceIndex {
                    image: dst_id,
                    subresource: dst_sub,
                },
                TextureCopyLocation::SubresourceIndex {
                    image: src_id,
                    subresource: src_sub,
                },
            ) => {
                let (Some(d), Some(s)) = (
                    self.resources.get_image(dst_id),
                    self.resources.get_image(src_id),
                ) else {
                    return;
                };
                let (d_mip, d_layer, d_aspect) = decode_subresource(&d, dst_sub);
                let (s_mip, s_layer, s_aspect) = decode_subresource(&s, src_sub);
                let (src_off, extent) = match src_box {
                    Some(b) => (
                        vk::Offset3D {
                            x: b.left as i32,
                            y: b.top as i32,
                            z: b.front as i32,
                        },
                        vk::Extent3D {
                            width: b.right.saturating_sub(b.left).max(1),
                            height: b.bottom.saturating_sub(b.top).max(1),
                            depth: b.back.saturating_sub(b.front).max(1),
                        },
                    ),
                    None => (
                        vk::Offset3D::default(),
                        vk::Extent3D {
                            width: ((s.desc.width as u32) >> s_mip).max(1),
                            height: (s.desc.height >> s_mip).max(1),
                            depth: if s.desc.dimension == 4 {
                                (u32::from(s.desc.depth_or_array_size) >> s_mip).max(1)
                            } else {
                                1
                            },
                        },
                    ),
                };
                let dst_off = vk::Offset3D {
                    x: dst_xyz[0] as i32,
                    y: dst_xyz[1] as i32,
                    z: dst_xyz[2] as i32,
                };
                let ds_fmt_mismatch = (d_aspect | s_aspect)
                    .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
                    && d.vk_format != s.vk_format;
                if (d_aspect & s_aspect).is_empty() || ds_fmt_mismatch {
                    let s_mip_w = ((s.desc.width as u32) >> s_mip).max(1);
                    let s_mip_h = (s.desc.height >> s_mip).max(1);
                    let s_mip_d = if s.desc.dimension == 4 {
                        (u32::from(s.desc.depth_or_array_size) >> s_mip).max(1)
                    } else {
                        1
                    };
                    let d_mip_w = ((d.desc.width as u32) >> d_mip).max(1);
                    let d_mip_h = (d.desc.height >> d_mip).max(1);
                    let d_mip_d = if d.desc.dimension == 4 {
                        (u32::from(d.desc.depth_or_array_size) >> d_mip).max(1)
                    } else {
                        1
                    };
                    let dims_valid = s.desc.dimension == d.desc.dimension
                        && s.desc.sample_desc.count == d.desc.sample_desc.count
                        && src_off.x >= 0
                        && src_off.y >= 0
                        && src_off.z >= 0
                        && dst_off.x >= 0
                        && dst_off.y >= 0
                        && dst_off.z >= 0
                        && (src_off.x as u32).saturating_add(extent.width) <= s_mip_w
                        && (src_off.y as u32).saturating_add(extent.height) <= s_mip_h
                        && (src_off.z as u32).saturating_add(extent.depth) <= s_mip_d
                        && (dst_off.x as u32).saturating_add(extent.width) <= d_mip_w
                        && (dst_off.y as u32).saturating_add(extent.height) <= d_mip_h
                        && (dst_off.z as u32).saturating_add(extent.depth) <= d_mip_d;
                    let can_maint8_direct = self.device.has_maintenance8
                        && slot.queue == QueueKind::Graphics
                        && dims_valid
                        && is_maintenance8_depth_color_compatible(
                            s.vk_format,
                            d.vk_format,
                            s_aspect,
                            d_aspect,
                        );
                    if !can_maint8_direct {
                        let depth_region = DepthExtractRegion {
                            src_mip: s_mip,
                            src_layer: s_layer,
                            src_offset: [src_off.x as u32, src_off.y as u32],
                            dst_mip: d_mip,
                            dst_layer: d_layer,
                            dst_offset: [dst_off.x as u32, dst_off.y as u32],
                            extent: [extent.width, extent.height],
                            layer_count: 1,
                        };
                        if dims_valid
                            && self.try_depth_extract(
                                &mut slot,
                                src_id,
                                &s,
                                s_aspect,
                                dst_id,
                                &d,
                                d_aspect,
                                std::slice::from_ref(&depth_region),
                                0,
                            )
                        {
                            return;
                        }
                        let bpp =
                            depth_color_copy_bpp(s.vk_format, d.vk_format, s_aspect, d_aspect);
                        let bytes = u64::from(extent.width)
                            * u64::from(extent.height)
                            * u64::from(extent.depth)
                            * bpp;
                        let src_region = vk::BufferImageCopy {
                            buffer_offset: 0,
                            buffer_row_length: 0,
                            buffer_image_height: 0,
                            image_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: s_aspect,
                                mip_level: s_mip,
                                base_array_layer: s_layer,
                                layer_count: 1,
                            },
                            image_offset: src_off,
                            image_extent: extent,
                        };
                        let dst_region = vk::BufferImageCopy {
                            buffer_offset: 0,
                            buffer_row_length: 0,
                            buffer_image_height: 0,
                            image_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: d_aspect,
                                mip_level: d_mip,
                                base_array_layer: d_layer,
                                layer_count: 1,
                            },
                            image_offset: dst_off,
                            image_extent: extent,
                        };
                        crate::prof::inc_img_copies();
                        crate::prof::inc_img_copies_staged();
                        log_staged_image_copy_once(&StagedCopySig {
                            src_fmt: s.vk_format,
                            dst_fmt: d.vk_format,
                            src_aspect: s_aspect,
                            dst_aspect: d_aspect,
                            width: extent.width,
                            height: extent.height,
                            sample_count: s.desc.sample_desc.count,
                            queue: slot.queue,
                            dims_valid,
                        });
                        let q_start = self
                            .prof
                            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
                        if is_depth_extract_pair(s.vk_format, d.vk_format)
                            && s_aspect == vk::ImageAspectFlags::DEPTH
                            && d_aspect == vk::ImageAspectFlags::DEPTH
                        {
                            inc_staged_depth_extract_fallbacks();
                        }
                        self.copy_image_via_staging(
                            &mut slot,
                            s.image,
                            &d,
                            std::slice::from_ref(&src_region),
                            std::slice::from_ref(&dst_region),
                            bytes,
                        );
                        self.prof.end_scope(
                            slot.buf,
                            slot.queue,
                            slot.rendering_active,
                            q_start,
                            StampKind::CopyImg,
                            0,
                            0,
                        );
                        return;
                    }
                }
                let region = vk::ImageCopy {
                    src_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: s_aspect,
                        mip_level: s_mip,
                        base_array_layer: s_layer,
                        layer_count: 1,
                    },
                    src_offset: src_off,
                    dst_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: d_aspect,
                        mip_level: d_mip,
                        base_array_layer: d_layer,
                        layer_count: 1,
                    },
                    dst_offset: dst_off,
                    extent,
                };
                crate::prof::inc_img_copies();
                let q_start = self
                    .prof
                    .begin_scope(slot.buf, slot.queue, slot.rendering_active);
                unsafe {
                    self.device.raw.cmd_copy_image(
                        slot.buf,
                        s.image,
                        vk::ImageLayout::GENERAL,
                        d.image,
                        vk::ImageLayout::GENERAL,
                        std::slice::from_ref(&region),
                    );
                    if s_aspect != d_aspect || ds_fmt_mismatch {
                        let post = post_image_copy_barrier(
                            d.image,
                            vk::ImageSubresourceRange {
                                aspect_mask: d_aspect,
                                base_mip_level: d_mip,
                                level_count: 1,
                                base_array_layer: d_layer,
                                layer_count: 1,
                            },
                            slot.queue == QueueKind::Copy,
                        );
                        let dep = vk::DependencyInfo::default()
                            .image_memory_barriers(std::slice::from_ref(&post));
                        self.device.raw.cmd_pipeline_barrier2(slot.buf, &dep);
                    }
                }
                self.prof.end_scope(
                    slot.buf,
                    slot.queue,
                    slot.rendering_active,
                    q_start,
                    StampKind::CopyImg,
                    0,
                    0,
                );
            }
            (
                TextureCopyLocation::SubresourceIndex {
                    image: dst_id,
                    subresource: dst_sub,
                },
                TextureCopyLocation::PlacedFootprint {
                    buffer: src_id,
                    footprint,
                },
            ) => {
                let (Some(d), Some(s)) = (
                    self.resources.get_image(dst_id),
                    self.resources.get_buffer(src_id),
                ) else {
                    return;
                };
                let (mip, layer, aspect) = decode_subresource(&d, dst_sub);
                let (row_len, img_height, raw_extent, buf_offset) =
                    footprint_copy_params(&footprint, src_box, None);
                let mip_w = ((d.desc.width as u32) >> mip).max(1);
                let mip_h = (d.desc.height >> mip).max(1);
                let mip_d = if d.desc.dimension == 4 {
                    (u32::from(d.desc.depth_or_array_size) >> mip).max(1)
                } else {
                    1
                };
                let extent = vk::Extent3D {
                    width: raw_extent.width.min(mip_w.saturating_sub(dst_xyz[0]).max(1)),
                    height: raw_extent.height.min(mip_h.saturating_sub(dst_xyz[1]).max(1)),
                    depth: raw_extent.depth.min(mip_d.saturating_sub(dst_xyz[2]).max(1)),
                };
                let region = vk::BufferImageCopy {
                    buffer_offset: buf_offset,
                    buffer_row_length: row_len,
                    buffer_image_height: img_height,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: aspect,
                        mip_level: mip,
                        base_array_layer: layer,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D {
                        x: dst_xyz[0] as i32,
                        y: dst_xyz[1] as i32,
                        z: dst_xyz[2] as i32,
                    },
                    image_extent: extent,
                };
                crate::prof::inc_img_copies();
                let q_start = self
                    .prof
                    .begin_scope(slot.buf, slot.queue, slot.rendering_active);
                unsafe {
                    self.device.raw.cmd_copy_buffer_to_image(
                        slot.buf,
                        s.buffer,
                        d.image,
                        vk::ImageLayout::GENERAL,
                        std::slice::from_ref(&region),
                    );
                }
                self.prof.end_scope(
                    slot.buf,
                    slot.queue,
                    slot.rendering_active,
                    q_start,
                    StampKind::CopyImg,
                    0,
                    1,
                );
            }
            (
                TextureCopyLocation::PlacedFootprint {
                    buffer: dst_id,
                    footprint,
                },
                TextureCopyLocation::SubresourceIndex {
                    image: src_id,
                    subresource: src_sub,
                },
            ) => {
                let (Some(d), Some(s)) = (
                    self.resources.get_buffer(dst_id),
                    self.resources.get_image(src_id),
                ) else {
                    return;
                };
                let (mip, layer, aspect) = decode_subresource(&s, src_sub);
                let (row_len, img_height, raw_extent, buf_offset) =
                    footprint_copy_params(&footprint, None, Some((src_box, dst_xyz)));
                let img_off = match src_box {
                    Some(b) => vk::Offset3D {
                        x: b.left as i32,
                        y: b.top as i32,
                        z: b.front as i32,
                    },
                    None => vk::Offset3D::default(),
                };
                let mip_w = ((s.desc.width as u32) >> mip).max(1);
                let mip_h = (s.desc.height >> mip).max(1);
                let mip_d = if s.desc.dimension == 4 {
                    (u32::from(s.desc.depth_or_array_size) >> mip).max(1)
                } else {
                    1
                };
                let extent = vk::Extent3D {
                    width: raw_extent
                        .width
                        .min(mip_w.saturating_sub(img_off.x.max(0) as u32).max(1)),
                    height: raw_extent
                        .height
                        .min(mip_h.saturating_sub(img_off.y.max(0) as u32).max(1)),
                    depth: raw_extent
                        .depth
                        .min(mip_d.saturating_sub(img_off.z.max(0) as u32).max(1)),
                };
                let region = vk::BufferImageCopy {
                    buffer_offset: buf_offset,
                    buffer_row_length: row_len,
                    buffer_image_height: img_height,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: aspect,
                        mip_level: mip,
                        base_array_layer: layer,
                        layer_count: 1,
                    },
                    image_offset: img_off,
                    image_extent: extent,
                };
                crate::prof::inc_img_copies();
                let q_start = self
                    .prof
                    .begin_scope(slot.buf, slot.queue, slot.rendering_active);
                unsafe {
                    self.device.raw.cmd_copy_image_to_buffer(
                        slot.buf,
                        s.image,
                        vk::ImageLayout::GENERAL,
                        d.buffer,
                        std::slice::from_ref(&region),
                    );
                }
                self.prof.end_scope(
                    slot.buf,
                    slot.queue,
                    slot.rendering_active,
                    q_start,
                    StampKind::CopyImg,
                    0,
                    2,
                );
            }
            (
                TextureCopyLocation::PlacedFootprint { .. },
                TextureCopyLocation::PlacedFootprint { .. },
            ) => {}
        }
    }

    pub fn cmd_resolve_subresource(
        &self,
        cmd: CmdListHandle,
        dst: ImageId,
        dst_sub: u32,
        src: ImageId,
        src_sub: u32,
        _format: DxgiFormat,
    ) {
        let (Some(d), Some(s)) = (self.resources.get_image(dst), self.resources.get_image(src))
        else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        let (d_mip, d_layer, d_aspect) = decode_subresource(&d, dst_sub);
        let (s_mip, s_layer, s_aspect) = decode_subresource(&s, src_sub);
        let region = vk::ImageResolve {
            src_subresource: vk::ImageSubresourceLayers {
                aspect_mask: s_aspect,
                mip_level: s_mip,
                base_array_layer: s_layer,
                layer_count: 1,
            },
            src_offset: vk::Offset3D::default(),
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: d_aspect,
                mip_level: d_mip,
                base_array_layer: d_layer,
                layer_count: 1,
            },
            dst_offset: vk::Offset3D::default(),
            extent: vk::Extent3D {
                width: ((d.desc.width as u32) >> d_mip).max(1),
                height: (d.desc.height >> d_mip).max(1),
                depth: 1,
            },
        };
        unsafe {
            self.device.raw.cmd_resolve_image(
                slot.buf,
                s.image,
                vk::ImageLayout::GENERAL,
                d.image,
                vk::ImageLayout::GENERAL,
                std::slice::from_ref(&region),
            );
        }
    }
}

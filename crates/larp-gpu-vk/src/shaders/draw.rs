use super::*;

impl InternalShaders {
    pub fn draw_depth_plane(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ResourceStore,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
    ) {
        self.draw_depth_plane_sub(
            cmd,
            resources,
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
    pub fn draw_depth_plane_sub(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ResourceStore,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
        first_mip: u32,
        mip_count: u32,
        first_slice: u32,
        slice_count: u32,
    ) {
        static DEPTH_PLANE_CALLS: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        static DEPTH_PLANE_ERRORS: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let call_num = DEPTH_PLANE_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        let vk_depth_fmt = dxgi_to_vk_format(depth_format, true);
        let pipeline = match self.get_depth_pipeline(vk_depth_fmt, sixteen_bit_steps) {
            Ok(p) => p,
            Err(e) => {
                let errs = DEPTH_PLANE_ERRORS.fetch_add(1, Ordering::Relaxed) + 1;
                tracing::warn!(call_num, errs, ?vk_depth_fmt, sixteen_bit_steps, error = %e, "draw_depth_plane: pipeline creation failed");
                return;
            }
        };
        let Some(twin_entry) = resources.get_image(twin) else {
            let errs = DEPTH_PLANE_ERRORS.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::warn!(call_num, errs, ?twin, "draw_depth_plane: missing twin image");
            return;
        };
        let Some(depth_entry) = resources.get_image(depth) else {
            let errs = DEPTH_PLANE_ERRORS.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::warn!(call_num, errs, ?depth, "draw_depth_plane: missing depth image");
            return;
        };
        let twin_fmt = if sixteen_bit_steps {
            vk::Format::R16_UINT
        } else {
            vk::Format::R32_SFLOAT
        };
        let depth_aspect = vk_format_aspect(vk_depth_fmt);
        let has_stencil = depth_aspect.contains(vk::ImageAspectFlags::STENCIL);
        let layers = depth_entry.array_layers.max(1);
        let mips = depth_entry.mip_levels.max(1);
        let mip_end = first_mip.saturating_add(mip_count).min(mips);
        let slice_end = first_slice.saturating_add(slice_count).min(layers);
        if first_mip >= mip_end || first_slice >= slice_end {
            return;
        }
        let raw = &self.device.raw;
        let pre_barriers = [
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(twin_entry.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: twin_entry.aspect,
                    base_mip_level: 0,
                    level_count: twin_entry.mip_levels.max(1),
                    base_array_layer: 0,
                    layer_count: twin_entry.array_layers.max(1),
                }),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .dst_access_mask(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(depth_entry.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: depth_entry.aspect,
                    base_mip_level: first_mip,
                    level_count: mip_end - first_mip,
                    base_array_layer: first_slice,
                    layer_count: slice_end - first_slice,
                }),
        ];
        let pre_dep = vk::DependencyInfo::default().image_memory_barriers(&pre_barriers);
        unsafe { raw.cmd_pipeline_barrier2(cmd, &pre_dep) };
        let mut drew_any = false;
        for slice in first_slice..slice_end {
            for mip in first_mip..mip_end {
                let twin_view = match resources.get_or_create_image_view(
                    twin,
                    vk::ImageViewType::TYPE_2D_ARRAY,
                    twin_fmt,
                    vk::ImageAspectFlags::COLOR,
                    mip,
                    1,
                    slice,
                    1,
                    vk::ComponentMapping::default(),
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        let errs = DEPTH_PLANE_ERRORS.fetch_add(1, Ordering::Relaxed) + 1;
                        tracing::warn!(call_num, errs, ?twin, ?twin_fmt, mip, slice, error = %e, "draw_depth_plane: twin view creation failed");
                        continue;
                    }
                };
                let depth_view = match resources.get_or_create_image_view(
                    depth,
                    vk::ImageViewType::TYPE_2D,
                    vk_depth_fmt,
                    depth_aspect,
                    mip,
                    1,
                    slice,
                    1,
                    vk::ComponentMapping::default(),
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        let errs = DEPTH_PLANE_ERRORS.fetch_add(1, Ordering::Relaxed) + 1;
                        tracing::warn!(call_num, errs, ?depth, ?vk_depth_fmt, mip, slice, error = %e, "draw_depth_plane: depth view creation failed");
                        continue;
                    }
                };
                let extent = vk::Extent2D {
                    width: ((depth_entry.desc.width as u32) >> mip).max(1),
                    height: (depth_entry.desc.height >> mip).max(1),
                };
                let set = self.depth_ring.next_set();
                let img_info = vk::DescriptorImageInfo::default()
                    .image_view(twin_view)
                    .image_layout(vk::ImageLayout::GENERAL);
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&img_info));
                let depth_att = vk::RenderingAttachmentInfo::default()
                    .image_view(depth_view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE);
                let mut render_info = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent,
                    })
                    .layer_count(1)
                    .depth_attachment(&depth_att);
                if has_stencil {
                    render_info = render_info.stencil_attachment(&depth_att);
                }
                let vp = vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: extent.width as f32,
                    height: extent.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                let scissor = vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                };
                unsafe {
                    raw.update_descriptor_sets(std::slice::from_ref(&write), &[]);
                    raw.cmd_begin_rendering(cmd, &render_info);
                    raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                    raw.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.depth_layout,
                        0,
                        std::slice::from_ref(&set),
                        &[],
                    );
                    raw.cmd_set_viewport(cmd, 0, std::slice::from_ref(&vp));
                    raw.cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor));
                    raw.cmd_draw(cmd, 3, 1, 0, 0);
                    raw.cmd_end_rendering(cmd);
                }
                drew_any = true;
            }
        }
        if drew_any {
            let post_barrier = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::ALL_COMMANDS,
                )
                .dst_access_mask(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                        | vk::AccessFlags2::MEMORY_READ
                        | vk::AccessFlags2::MEMORY_WRITE,
                )
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(depth_entry.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: depth_entry.aspect,
                    base_mip_level: first_mip,
                    level_count: mip_end - first_mip,
                    base_array_layer: first_slice,
                    layer_count: slice_end - first_slice,
                });
            let post_dep =
                vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&post_barrier));
            unsafe { raw.cmd_pipeline_barrier2(cmd, &post_dep) };
        }
        if call_num == 1 {
            tracing::info!(?twin, ?depth, ?vk_depth_fmt, sixteen_bit_steps, drew_any, "draw_depth_plane: first invocation");
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_present_plane(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ResourceStore,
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
        let vk_back_fmt = resources
            .get_image(back)
            .map(|e| e.vk_format)
            .unwrap_or_else(|| dxgi_to_vk_format(back_format, is_depth_dxgi(back_format)));
        let Ok(pipeline) = self.get_present_pipeline(vk_back_fmt, blend) else {
            return;
        };
        let vk_src_fmt = dxgi_to_vk_format(src_format, is_depth_dxgi(src_format));
        let Ok(src_view) = resources.get_or_create_image_view(
            src,
            vk::ImageViewType::TYPE_2D,
            vk_src_fmt,
            vk::ImageAspectFlags::COLOR,
            0,
            1,
            0,
            1,
            vk::ComponentMapping::default(),
        ) else {
            return;
        };
        let Ok(back_view) = resources.get_or_create_image_view(
            back,
            vk::ImageViewType::TYPE_2D,
            vk_back_fmt,
            vk::ImageAspectFlags::COLOR,
            0,
            1,
            0,
            1,
            vk::ComponentMapping::default(),
        ) else {
            return;
        };
        let set = self.present_ring.next_set();
        let img_info = vk::DescriptorImageInfo::default()
            .sampler(self.linear_sampler)
            .image_view(src_view)
            .image_layout(vk::ImageLayout::GENERAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&img_info));
        let (max_w, max_h) = resources
            .get_image(back)
            .map(|e| ((e.desc.width as u32).max(1), e.desc.height.max(1)))
            .unwrap_or((back_size[0].max(1), back_size[1].max(1)));
        let extent = vk::Extent2D {
            width: back_size[0].max(1).min(max_w),
            height: back_size[1].max(1).min(max_h),
        };
        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(back_view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let render_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_att));
        let vp = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        };
        let push = PresentPlanePush {
            exposure_mul,
            paper_white_nits,
            flags,
        };
        let raw = &self.device.raw;
        unsafe {
            raw.update_descriptor_sets(std::slice::from_ref(&write), &[]);
            raw.cmd_begin_rendering(cmd, &render_info);
            raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            raw.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.present_layout,
                0,
                std::slice::from_ref(&set),
                &[],
            );
            raw.cmd_push_constants(
                cmd,
                self.present_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                as_bytes(&push),
            );
            raw.cmd_set_viewport(cmd, 0, std::slice::from_ref(&vp));
            raw.cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor));
            raw.cmd_draw(cmd, 3, 1, 0, 0);
            raw.cmd_end_rendering(cmd);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_nis_sharpen(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ResourceStore,
        src: ImageId,
        dst: ImageId,
        format: DxgiFormat,
        config_words: &[u32; 28],
        width: u32,
        height: u32,
        hdr: bool,
    ) -> BackendResult<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let vk_fmt = dxgi_to_vk_format(format, is_depth_dxgi(format));
        let src_view = resources.get_or_create_image_view(
            src,
            vk::ImageViewType::TYPE_2D,
            vk_fmt,
            vk::ImageAspectFlags::COLOR,
            0,
            1,
            0,
            1,
            vk::ComponentMapping::default(),
        )?;
        let dst_view = resources.get_or_create_image_view(
            dst,
            vk::ImageViewType::TYPE_2D,
            vk_fmt,
            vk::ImageAspectFlags::COLOR,
            0,
            1,
            0,
            1,
            vk::ComponentMapping::default(),
        )?;
        let set = self.nis_ring.next_set();
        let samp_info = vk::DescriptorImageInfo::default().sampler(self.linear_sampler);
        let src_info = vk::DescriptorImageInfo::default()
            .image_view(src_view)
            .image_layout(vk::ImageLayout::GENERAL);
        let dst_info = vk::DescriptorImageInfo::default()
            .image_view(dst_view)
            .image_layout(vk::ImageLayout::GENERAL);
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&samp_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&src_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&dst_info)),
        ];
        let pipeline = if hdr { self.nis_hdr } else { self.nis_sdr };
        let raw = &self.device.raw;
        unsafe {
            raw.update_descriptor_sets(&writes, &[]);
            raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            raw.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.nis_layout,
                0,
                std::slice::from_ref(&set),
                &[],
            );
            raw.cmd_push_constants(
                cmd,
                self.nis_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(config_words),
            );
            raw.cmd_dispatch(
                cmd,
                width.div_ceil(NIS_BLOCK),
                height.div_ceil(NIS_BLOCK),
                1,
            );
        }
        Ok(())
    }
}

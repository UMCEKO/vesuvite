use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Set0BindPlan {
    pub bind_buffers: bool,
    pub set_offsets_or_sets: bool,
}

// Region wants imply descriptor-buffer mode; Set wants are classic and never bind buffers.
pub(super) fn set0_bind_plan(
    bound: Set0Bind,
    want: Set0Bind,
    buffers_bound: bool,
    force: bool,
) -> Set0BindPlan {
    let bind_buffers = matches!(want, Set0Bind::Region(_)) && !buffers_bound;
    // Binding buffers resets every offset on the command buffer, so offsets must follow it.
    let set_offsets_or_sets = want != Set0Bind::Unbound && (force || bind_buffers || bound != want);
    Set0BindPlan {
        bind_buffers,
        set_offsets_or_sets,
    }
}

// vkCmdBindDescriptorBuffersEXT resets the offsets of both bind points.
pub(super) fn other_bind_point_after_plan(plan: Set0BindPlan, other: Set0Bind) -> Set0Bind {
    if plan.bind_buffers {
        Set0Bind::Unbound
    } else {
        other
    }
}

impl CmdManager {
    pub(super) fn bind_set0(
        &self,
        slot: &mut CmdListSlot,
        bp: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        want: Set0Bind,
        force: bool,
    ) {
        let gfx = bp == vk::PipelineBindPoint::GRAPHICS;
        let (bound, other) = if gfx {
            (slot.bound_set0_gfx, slot.bound_set0_compute)
        } else {
            (slot.bound_set0_compute, slot.bound_set0_gfx)
        };
        let plan = set0_bind_plan(bound, want, slot.desc_buffers_bound, force);
        let other = other_bind_point_after_plan(plan, other);
        if plan.bind_buffers {
            // Copy-queue pools cannot bind descriptor buffers; they never carry a pipeline.
            debug_assert!(slot.queue != QueueKind::Copy);
            let binding = self
                .descriptors
                .descriptor_buffer_binding()
                .expect("Region set0 requires a descriptor buffer");
            let infos = [vk::DescriptorBufferBindingInfoEXT::default()
                .address(binding.address)
                .usage(binding.usage)];
            unsafe {
                self.desc_buffer_ext()
                    .cmd_bind_descriptor_buffers(slot.buf, &infos);
            }
            slot.desc_buffers_bound = true;
        }
        if plan.set_offsets_or_sets {
            match want {
                Set0Bind::Set(set) => unsafe {
                    self.device.raw.cmd_bind_descriptor_sets(
                        slot.buf,
                        bp,
                        layout,
                        0,
                        std::slice::from_ref(&set),
                        &[],
                    );
                },
                Set0Bind::Region(idx) => unsafe {
                    self.desc_buffer_ext().cmd_set_descriptor_buffer_offsets(
                        slot.buf,
                        bp,
                        layout,
                        0,
                        &[0],
                        &[self.descriptors.region_offset(idx)],
                    );
                },
                Set0Bind::Unbound => unreachable!("plan never sets offsets for Unbound"),
            }
        }
        if gfx {
            slot.bound_set0_compute = other;
            if plan.set_offsets_or_sets {
                slot.bound_set0_gfx = want;
            }
        } else {
            slot.bound_set0_gfx = other;
            if plan.set_offsets_or_sets {
                slot.bound_set0_compute = want;
            }
        }
    }

    pub(super) fn bind_static_samplers(
        &self,
        slot: &CmdListSlot,
        bp: vk::PipelineBindPoint,
        info: &PipelineBindingInfo,
    ) {
        // Compute layouts only carry the set1 static samplers.
        let sets = [(1u32, info.set1), (2u32, info.set2)];
        let count = if bp == vk::PipelineBindPoint::GRAPHICS {
            2
        } else {
            1
        };
        for &(index, bind) in &sets[..count] {
            match bind {
                None => {}
                Some(SamplerSetBind::Set(set)) => unsafe {
                    self.device.raw.cmd_bind_descriptor_sets(
                        slot.buf,
                        bp,
                        info.layout,
                        index,
                        std::slice::from_ref(&set),
                        &[],
                    );
                },
                Some(SamplerSetBind::Embedded) => unsafe {
                    self.desc_buffer_ext()
                        .cmd_bind_descriptor_buffer_embedded_samplers(
                            slot.buf,
                            bp,
                            info.layout,
                            index,
                        );
                },
            }
        }
    }

    fn desc_buffer_ext(&self) -> &ash::ext::descriptor_buffer::Device {
        &self
            .device
            .desc_buffer
            .as_ref()
            .expect("descriptor buffer bind requires descriptor-buffer mode")
            .ext
    }

    pub fn cmd_set_render_targets(
        &self,
        cmd: CmdListHandle,
        color: &[(ImageId, RtvDesc)],
        depth: Option<(ImageId, DsvDesc)>,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if slot.render_targets.as_slice() == color && slot.depth_target == depth {
            return;
        }
        self.end_rendering_slot(&mut slot);
        slot.render_targets.clear();
        slot.render_targets.extend_from_slice(color);
        slot.depth_target = depth;
    }

    pub fn cmd_clear_rtv(
        &self,
        cmd: CmdListHandle,
        image: ImageId,
        desc: &RtvDesc,
        rgba: [f32; 4],
        rects: &[Rect],
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = self.resources.get_image(image) else {
            return;
        };
        let fmt = if desc.format != DxgiFormat::UNKNOWN {
            dxgi_to_vk_format(desc.format, false)
        } else {
            entry.vk_format
        };
        let total_slices = if entry.desc.dimension == 4 {
            (u32::from(entry.desc.depth_or_array_size) >> desc.mip_slice).max(1)
        } else {
            entry.array_layers
        };
        let (view_type, layer_count) = rtv_view_type(
            desc.dimension,
            desc.array_size,
            desc.first_array_slice,
            total_slices,
        );
        let extent = mip_extent(entry.desc.width as u32, entry.desc.height, desc.mip_slice);
        let clear_color = clear_color_for_format(fmt, rgba);
        let clear_layers = layer_count.max(1);
        if slot.rendering_active
            && clear_layers <= slot.active_render_layers
            && let Some(color_idx) = slot.render_targets.iter().position(|&(rt_img, rt_desc)| {
                let rt_fmt = if rt_desc.format != DxgiFormat::UNKNOWN {
                    dxgi_to_vk_format(rt_desc.format, false)
                } else {
                    entry.vk_format
                };
                rt_img == image
                    && rt_fmt == fmt
                    && rt_desc.mip_slice == desc.mip_slice
                    && rt_desc.first_array_slice == desc.first_array_slice
                    && rt_desc.array_size == desc.array_size
                    && rt_desc.dimension == desc.dimension
            })
        {
            let clear_att = vk::ClearAttachment {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                color_attachment: color_idx as u32,
                clear_value: vk::ClearValue { color: clear_color },
            };
            if rects.is_empty() {
                if extent.width <= slot.active_render_extent.width
                    && extent.height <= slot.active_render_extent.height
                {
                    let clear_rect = vk::ClearRect {
                        rect: vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent,
                        },
                        base_array_layer: 0,
                        layer_count: clear_layers,
                    };
                    crate::prof::inc_clears_rtv();
                    unsafe {
                        self.device.raw.cmd_clear_attachments(
                            slot.buf,
                            std::slice::from_ref(&clear_att),
                            std::slice::from_ref(&clear_rect),
                        );
                    }
                    return;
                }
            } else {
                let clear_rects = clamp_clear_rects(rects, extent, clear_layers);
                let fits = clear_rects.iter().all(|r| {
                    r.rect.offset.x.saturating_add(r.rect.extent.width as i32)
                        <= slot.active_render_extent.width as i32
                        && r.rect.offset.y.saturating_add(r.rect.extent.height as i32)
                            <= slot.active_render_extent.height as i32
                });
                if fits {
                    crate::prof::inc_clears_rtv();
                    if !clear_rects.is_empty() {
                        unsafe {
                            self.device.raw.cmd_clear_attachments(
                                slot.buf,
                                std::slice::from_ref(&clear_att),
                                &clear_rects,
                            );
                        }
                    }
                    return;
                }
            }
        }
        self.end_rendering_slot(&mut slot);
        let Ok(view) = self.resources.get_or_create_image_view(
            image,
            view_type,
            fmt,
            vk::ImageAspectFlags::COLOR,
            desc.mip_slice,
            1,
            desc.first_array_slice,
            layer_count,
            vk::ComponentMapping::default(),
        ) else {
            return;
        };
        let load_op = if rects.is_empty() {
            vk::AttachmentLoadOp::CLEAR
        } else {
            vk::AttachmentLoadOp::LOAD
        };
        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(load_op)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue { color: clear_color });
        let info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            })
            .layer_count(layer_count.max(1))
            .color_attachments(std::slice::from_ref(&color_att));
        crate::prof::inc_clears_rtv();
        let q_start = self.prof.begin_scope(slot.buf, slot.queue, false);
        unsafe {
            self.device.raw.cmd_begin_rendering(slot.buf, &info);
            if !rects.is_empty() {
                let clear_att = vk::ClearAttachment {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    color_attachment: 0,
                    clear_value: vk::ClearValue { color: clear_color },
                };
                let clear_rects = clamp_clear_rects(rects, extent, layer_count.max(1));
                if !clear_rects.is_empty() {
                    self.device.raw.cmd_clear_attachments(
                        slot.buf,
                        std::slice::from_ref(&clear_att),
                        &clear_rects,
                    );
                }
            }
            self.device.raw.cmd_end_rendering(slot.buf);
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            false,
            q_start,
            StampKind::ClearRtv,
            0,
            rects.len() as u32,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_clear_dsv(
        &self,
        cmd: CmdListHandle,
        image: ImageId,
        desc: &DsvDesc,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: &[Rect],
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = self.resources.get_image(image) else {
            return;
        };
        let fmt = if desc.format != DxgiFormat::UNKNOWN {
            dxgi_to_vk_format(desc.format, true)
        } else {
            entry.vk_format
        };
        let aspect = vk_format_aspect(fmt);
        let clear_depth = (flags & 1) != 0 && aspect.contains(vk::ImageAspectFlags::DEPTH);
        let clear_stencil = (flags & 2) != 0 && aspect.contains(vk::ImageAspectFlags::STENCIL);
        if !clear_depth && !clear_stencil {
            return;
        }
        let (view_type, layer_count) = dsv_view_type(
            desc.dimension,
            desc.array_size,
            desc.first_array_slice,
            entry.array_layers,
        );
        let extent = mip_extent(entry.desc.width as u32, entry.desc.height, desc.mip_slice);
        let clear_val = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth,
                stencil: u32::from(stencil),
            },
        };
        let clear_layers = layer_count.max(1);
        if slot.rendering_active
            && clear_layers <= slot.active_render_layers
            && let Some((active_img, active_dsv)) = slot.depth_target
        {
            let active_fmt = if active_dsv.format != DxgiFormat::UNKNOWN {
                dxgi_to_vk_format(active_dsv.format, true)
            } else {
                entry.vk_format
            };
            let depth_ro = (active_dsv.flags & 1) != 0;
            let stencil_ro = (active_dsv.flags & 2) != 0;
            let writable = (!clear_depth || !depth_ro) && (!clear_stencil || !stencil_ro);
            if active_img == image
                && active_fmt == fmt
                && active_dsv.mip_slice == desc.mip_slice
                && active_dsv.first_array_slice == desc.first_array_slice
                && active_dsv.array_size == desc.array_size
                && active_dsv.dimension == desc.dimension
                && writable
            {
                let mut clear_aspect = vk::ImageAspectFlags::empty();
                if clear_depth {
                    clear_aspect |= vk::ImageAspectFlags::DEPTH;
                }
                if clear_stencil {
                    clear_aspect |= vk::ImageAspectFlags::STENCIL;
                }
                let clear_att = vk::ClearAttachment {
                    aspect_mask: clear_aspect,
                    color_attachment: 0,
                    clear_value: clear_val,
                };
                if rects.is_empty() {
                    if extent.width <= slot.active_render_extent.width
                        && extent.height <= slot.active_render_extent.height
                    {
                        let clear_rect = vk::ClearRect {
                            rect: vk::Rect2D {
                                offset: vk::Offset2D { x: 0, y: 0 },
                                extent,
                            },
                            base_array_layer: 0,
                            layer_count: clear_layers,
                        };
                        crate::prof::inc_clears_dsv();
                        unsafe {
                            self.device.raw.cmd_clear_attachments(
                                slot.buf,
                                std::slice::from_ref(&clear_att),
                                std::slice::from_ref(&clear_rect),
                            );
                        }
                        return;
                    }
                } else {
                    let clear_rects = clamp_clear_rects(rects, extent, clear_layers);
                    let fits = clear_rects.iter().all(|r| {
                        r.rect.offset.x.saturating_add(r.rect.extent.width as i32)
                            <= slot.active_render_extent.width as i32
                            && r.rect.offset.y.saturating_add(r.rect.extent.height as i32)
                                <= slot.active_render_extent.height as i32
                    });
                    if fits {
                        crate::prof::inc_clears_dsv();
                        if !clear_rects.is_empty() {
                            unsafe {
                                self.device.raw.cmd_clear_attachments(
                                    slot.buf,
                                    std::slice::from_ref(&clear_att),
                                    &clear_rects,
                                );
                            }
                        }
                        return;
                    }
                }
            }
        }
        self.end_rendering_slot(&mut slot);
        let Ok(view) = self.resources.get_or_create_image_view(
            image,
            view_type,
            fmt,
            aspect,
            desc.mip_slice,
            1,
            desc.first_array_slice,
            layer_count,
            vk::ComponentMapping::default(),
        ) else {
            return;
        };
        let depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(if rects.is_empty() && clear_depth {
                vk::AttachmentLoadOp::CLEAR
            } else {
                vk::AttachmentLoadOp::LOAD
            })
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear_val);
        let stencil_att = vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(if rects.is_empty() && clear_stencil {
                vk::AttachmentLoadOp::CLEAR
            } else {
                vk::AttachmentLoadOp::LOAD
            })
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear_val);
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            })
            .layer_count(layer_count.max(1));
        if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            info = info.depth_attachment(&depth_att);
        }
        if aspect.contains(vk::ImageAspectFlags::STENCIL) {
            info = info.stencil_attachment(&stencil_att);
        }
        crate::prof::inc_clears_dsv();
        let q_start = self.prof.begin_scope(slot.buf, slot.queue, false);
        unsafe {
            self.device.raw.cmd_begin_rendering(slot.buf, &info);
            if !rects.is_empty() {
                let mut clear_aspect = vk::ImageAspectFlags::empty();
                if clear_depth {
                    clear_aspect |= vk::ImageAspectFlags::DEPTH;
                }
                if clear_stencil {
                    clear_aspect |= vk::ImageAspectFlags::STENCIL;
                }
                let clear_att = vk::ClearAttachment {
                    aspect_mask: clear_aspect,
                    color_attachment: 0,
                    clear_value: clear_val,
                };
                let clear_rects = clamp_clear_rects(rects, extent, layer_count.max(1));
                if !clear_rects.is_empty() {
                    self.device.raw.cmd_clear_attachments(
                        slot.buf,
                        std::slice::from_ref(&clear_att),
                        &clear_rects,
                    );
                }
            }
            self.device.raw.cmd_end_rendering(slot.buf);
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            false,
            q_start,
            StampKind::ClearDsv,
            0,
            rects.len() as u32,
        );
    }

    pub fn cmd_set_viewports(&self, cmd: CmdListHandle, viewports: &[Viewport]) {
        if viewports.is_empty() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let mut vp_stack = [vk::Viewport::default(); 16];
        let mut vp_heap = Vec::new();
        // Negative viewport height flips Vulkan clip Y to match D3D12 without shader Y negation.
        let vk_vps: &[vk::Viewport] = if viewports.len() <= vp_stack.len() {
            for (i, vp) in viewports.iter().enumerate() {
                vp_stack[i] = vk::Viewport {
                    x: vp.top_left_x,
                    y: vp.top_left_y + vp.height,
                    width: vp.width,
                    height: -vp.height,
                    min_depth: vp.min_depth,
                    max_depth: vp.max_depth,
                };
            }
            &vp_stack[..viewports.len()]
        } else {
            vp_heap.reserve(viewports.len());
            for vp in viewports {
                vp_heap.push(vk::Viewport {
                    x: vp.top_left_x,
                    y: vp.top_left_y + vp.height,
                    width: vp.width,
                    height: -vp.height,
                    min_depth: vp.min_depth,
                    max_depth: vp.max_depth,
                });
            }
            vp_heap.as_slice()
        };
        if !slot.vp_dirty && !slot.dyn_defaults_dirty && viewports_eq(&slot.viewports, vk_vps) {
            return;
        }
        if slot.rendering_active && slot.render_targets.is_empty() && slot.depth_target.is_none() {
            self.end_rendering_slot(&mut slot);
        }
        unsafe {
            self.device
                .raw
                .cmd_set_viewport_with_count(slot.buf, vk_vps);
        }
        slot.viewports.clear();
        slot.viewports.extend_from_slice(vk_vps);
        slot.vp_dirty = false;
    }

    pub fn cmd_set_scissors(&self, cmd: CmdListHandle, rects: &[Rect]) {
        if rects.is_empty() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let mut sc_stack = [vk::Rect2D::default(); 16];
        let mut sc_heap = Vec::new();
        let vk_rects: &[vk::Rect2D] = if rects.len() <= sc_stack.len() {
            for (i, r) in rects.iter().enumerate() {
                let x0 = r.left.max(0);
                let y0 = r.top.max(0);
                let x1 = r.right.max(x0);
                let y1 = r.bottom.max(y0);
                sc_stack[i] = vk::Rect2D {
                    offset: vk::Offset2D { x: x0, y: y0 },
                    extent: vk::Extent2D {
                        width: (x1 - x0) as u32,
                        height: (y1 - y0) as u32,
                    },
                };
            }
            &sc_stack[..rects.len()]
        } else {
            sc_heap.reserve(rects.len());
            for r in rects {
                let x0 = r.left.max(0);
                let y0 = r.top.max(0);
                let x1 = r.right.max(x0);
                let y1 = r.bottom.max(y0);
                sc_heap.push(vk::Rect2D {
                    offset: vk::Offset2D { x: x0, y: y0 },
                    extent: vk::Extent2D {
                        width: (x1 - x0) as u32,
                        height: (y1 - y0) as u32,
                    },
                });
            }
            sc_heap.as_slice()
        };
        if !slot.scissor_dirty
            && !slot.dyn_defaults_dirty
            && slot.scissors.as_slice() == vk_rects
        {
            return;
        }
        if slot.rendering_active && slot.render_targets.is_empty() && slot.depth_target.is_none() {
            self.end_rendering_slot(&mut slot);
        }
        unsafe {
            self.device
                .raw
                .cmd_set_scissor_with_count(slot.buf, vk_rects);
        }
        slot.scissors.clear();
        slot.scissors.extend_from_slice(vk_rects);
        slot.scissor_dirty = false;
    }

    pub fn cmd_set_blend_factor(&self, cmd: CmdListHandle, factor: [f32; 4]) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if !slot.dyn_defaults_dirty && blend_eq(slot.blend_constants, factor) {
            return;
        }
        slot.blend_constants = factor;
        unsafe {
            self.device.raw.cmd_set_blend_constants(slot.buf, &factor);
        }
    }

    pub fn cmd_set_stencil_ref(&self, cmd: CmdListHandle, reference: u32) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if !slot.dyn_defaults_dirty && slot.stencil_ref == reference {
            return;
        }
        slot.stencil_ref = reference;
        unsafe {
            self.device.raw.cmd_set_stencil_reference(
                slot.buf,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                reference,
            );
        }
    }

    pub fn cmd_set_depth_bounds(&self, cmd: CmdListHandle, min: f32, max: f32) {
        if !self.device.caps.depth_bounds {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if !slot.dyn_defaults_dirty
            && slot.depth_bounds.0.to_bits() == min.to_bits()
            && slot.depth_bounds.1.to_bits() == max.to_bits()
        {
            return;
        }
        slot.depth_bounds = (min, max);
        unsafe {
            self.device.raw.cmd_set_depth_bounds(slot.buf, min, max);
        }
    }

    pub fn cmd_set_primitive_topology(&self, cmd: CmdListHandle, topology: u32) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let prev_topo = slot.topology;
        slot.topology = topology;
        let strip_cut = slot
            .bound_gfx
            .map_or(IndexStripCut::Disabled, |g| g.strip_cut);
        let restart = should_enable_primitive_restart(&slot, strip_cut);
        if !slot.dyn_defaults_dirty
            && prev_topo == topology
            && slot.primitive_restart_enabled == Some(restart)
        {
            return;
        }
        let vk_topo = map_topology(topology);
        unsafe {
            self.device
                .raw
                .cmd_set_primitive_topology(slot.buf, vk_topo);
            if slot.primitive_restart_enabled != Some(restart) {
                self.device
                    .raw
                    .cmd_set_primitive_restart_enable(slot.buf, restart);
                slot.primitive_restart_enabled = Some(restart);
            }
        }
    }

    pub(super) fn bind_pipeline_in_slot(
        &self,
        slot: &mut CmdListSlot,
        pipeline: PipelineId,
        info: PipelineBindingInfo,
    ) {
        let raw = &self.device.raw;
        match info.bind_point {
            vk::PipelineBindPoint::GRAPHICS => {
                let set0 = self.pin_set0(slot);
                let same = slot.bound_gfx_handle == Some(pipeline)
                    && slot.bound_gfx.is_some_and(|b| b.pipeline == info.pipeline)
                    && slot.bound_set0_gfx == set0;
                if !same {
                    unsafe {
                        raw.cmd_bind_pipeline(slot.buf, info.bind_point, info.pipeline);
                    }
                    self.bind_set0(
                        slot,
                        vk::PipelineBindPoint::GRAPHICS,
                        info.layout,
                        set0,
                        false,
                    );
                    self.bind_static_samplers(slot, vk::PipelineBindPoint::GRAPHICS, &info);
                    slot.bound_gfx = Some(info);
                    slot.bound_gfx_handle = Some(pipeline);
                    slot.gfx_push_dirty = true;
                }
                if slot.dyn_defaults_dirty {
                    unsafe {
                        raw.cmd_set_primitive_topology(slot.buf, map_topology(slot.topology));
                        raw.cmd_set_blend_constants(slot.buf, &slot.blend_constants);
                        raw.cmd_set_stencil_reference(
                            slot.buf,
                            vk::StencilFaceFlags::FRONT_AND_BACK,
                            slot.stencil_ref,
                        );
                        if self.device.caps.depth_bounds {
                            raw.cmd_set_depth_bounds(
                                slot.buf,
                                slot.depth_bounds.0,
                                slot.depth_bounds.1,
                            );
                        }
                    }
                    slot.dyn_defaults_dirty = false;
                }
                if let Some(ds) = info.dyn_state {
                    self.apply_dynamic_graphics_state(slot, ds);
                }
                if !info.is_mesh {
                    let restart = should_enable_primitive_restart(slot, info.strip_cut);
                    if slot.primitive_restart_enabled != Some(restart) {
                        unsafe {
                            raw.cmd_set_primitive_restart_enable(slot.buf, restart);
                        }
                        slot.primitive_restart_enabled = Some(restart);
                    }
                }
            }
            vk::PipelineBindPoint::COMPUTE => {
                let set0 = self.pin_set0(slot);
                let same = slot.bound_compute_handle == Some(pipeline)
                    && slot
                        .bound_compute
                        .is_some_and(|b| b.pipeline == info.pipeline)
                    && slot.bound_set0_compute == set0;
                if !same {
                    unsafe {
                        raw.cmd_bind_pipeline(slot.buf, info.bind_point, info.pipeline);
                    }
                    self.bind_set0(
                        slot,
                        vk::PipelineBindPoint::COMPUTE,
                        info.layout,
                        set0,
                        false,
                    );
                    self.bind_static_samplers(slot, vk::PipelineBindPoint::COMPUTE, &info);
                    slot.bound_compute = Some(info);
                    slot.bound_compute_handle = Some(pipeline);
                    slot.compute_push_dirty = true;
                }
            }
            _ => {}
        }
    }

    pub fn cmd_set_pipeline(&self, cmd: CmdListHandle, pipeline: PipelineId) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let Some(info) = self.pipelines.get_pipeline_for_bind(pipeline) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.bind_pipeline_in_slot(&mut slot, pipeline, info);
    }
}

use super::*;
use std::sync::atomic::AtomicU64;

const UAV_CLASS_NAMES: [&str; 6] = [
    "rp",
    "copy_q",
    "compute_q",
    "direct_cs",
    "direct_gfx",
    "direct_none",
];
const UAV_PROBE_LOG_INTERVAL_MS: u64 = 5000;
static UAV_GLOBAL_BY_CLASS: [AtomicU64; UAV_CLASS_NAMES.len()] =
    [const { AtomicU64::new(0) }; UAV_CLASS_NAMES.len()];
static UAV_BUFFER_TOTAL: AtomicU64 = AtomicU64::new(0);
static UAV_LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);

// Approximate: bound_* persist after a pass ends, so direct_* classes are a best guess.
fn uav_stage_class(slot: &CmdListSlot) -> usize {
    if slot.rendering_active {
        0
    } else if slot.queue == QueueKind::Copy {
        1
    } else if slot.queue == QueueKind::Compute {
        2
    } else if slot.bound_compute.is_some() {
        3
    } else if slot.bound_gfx.is_some() {
        4
    } else {
        5
    }
}

fn log_uav_probe_throttled() {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let now_ms = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64;
    let last = UAV_LAST_LOG_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(last) < UAV_PROBE_LOG_INTERVAL_MS
        || UAV_LAST_LOG_MS
            .compare_exchange(last, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let mut global_total = 0u64;
    let mut by_class = String::new();
    for (name, counter) in UAV_CLASS_NAMES.iter().zip(&UAV_GLOBAL_BY_CLASS) {
        let n = counter.load(Ordering::Relaxed);
        global_total += n;
        by_class.push_str(&format!(" {name}={n}"));
    }
    tracing::info!(
        target: "larp_gpu_vk::cmd",
        "vk_uav_probe: uav_global={global_total} uav_buffer={}{by_class}",
        UAV_BUFFER_TOTAL.load(Ordering::Relaxed)
    );
}

impl CmdManager {
    pub(super) fn end_rendering_slot(&self, slot: &mut CmdListSlot) {
        if slot.rendering_active {
            if let Some((q_pool, q_idx, _, begun)) = slot.active_occlusion
                && begun
            {
                unsafe {
                    self.device.raw.cmd_end_query(slot.buf, q_pool, q_idx);
                }
                slot.active_occlusion = None;
            }
            unsafe {
                self.device.raw.cmd_end_rendering(slot.buf);
            }
            slot.rendering_active = false;
            slot.active_render_extent = vk::Extent2D::default();
            slot.active_render_layers = 0;
            if let Some((q_start, pso_raw, draw_count)) = slot.rp_scope.take() {
                self.prof.end_scope(
                    slot.buf,
                    slot.queue,
                    false,
                    Some(q_start),
                    StampKind::RenderPass,
                    pso_raw,
                    draw_count,
                );
            }
        }
    }

    pub(super) fn no_attachment_extent(&self, slot: &CmdListSlot) -> vk::Extent2D {
        let mut width = 0u32;
        let mut height = 0u32;
        for vp in &slot.viewports {
            let max_x = vp.x.max(vp.x + vp.width);
            let max_y = vp.y.max(vp.y + vp.height);
            if max_x.is_finite() && max_x > 0.0 {
                width = width.max(max_x.ceil().min(self.max_framebuffer_width as f32) as u32);
            }
            if max_y.is_finite() && max_y > 0.0 {
                height = height.max(max_y.ceil().min(self.max_framebuffer_height as f32) as u32);
            }
        }
        let need_w = width == 0;
        let need_h = height == 0;
        if need_w || need_h {
            for r in &slot.scissors {
                let sc_w = (r.offset.x.max(0) as u32).saturating_add(r.extent.width);
                let sc_h = (r.offset.y.max(0) as u32).saturating_add(r.extent.height);
                if need_w {
                    width = width.max(sc_w);
                }
                if need_h {
                    height = height.max(sc_h);
                }
            }
        }
        if width == 0 {
            width = 4096;
        }
        if height == 0 {
            height = 4096;
        }
        vk::Extent2D {
            width: width.clamp(1, self.max_framebuffer_width),
            height: height.clamp(1, self.max_framebuffer_height),
        }
    }

    pub(super) fn ensure_rendering_slot(&self, slot: &mut CmdListSlot) {
        if slot.rendering_active {
            return;
        }
        let no_attachments = slot.render_targets.is_empty() && slot.depth_target.is_none();
        let mut extent: Option<vk::Extent2D> = None;
        let mut layers = 1u32;
        if no_attachments {
            extent = Some(self.no_attachment_extent(slot));
            layers = self.max_framebuffer_layers.min(2048).max(1);
        }
        let null_color_att = vk::RenderingAttachmentInfo::default()
            .image_view(vk::ImageView::null())
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::NONE);
        let mut color_stack = [null_color_att; 8];
        let mut color_heap = Vec::new();
        let use_heap = slot.render_targets.len() > color_stack.len();
        if use_heap {
            color_heap.reserve(slot.render_targets.len());
        }
        let mut color_count = 0usize;
        for &(img_id, rtv) in &slot.render_targets {
            let Some(entry) = self.resources.get_image(img_id) else {
                if use_heap {
                    color_heap.push(null_color_att);
                } else {
                    color_stack[color_count] = null_color_att;
                    color_count += 1;
                }
                continue;
            };
            let fmt = if rtv.format != DxgiFormat::UNKNOWN {
                dxgi_to_vk_format(rtv.format, false)
            } else {
                entry.vk_format
            };
            let total_slices = if entry.desc.dimension == 4 {
                (u32::from(entry.desc.depth_or_array_size) >> rtv.mip_slice).max(1)
            } else {
                entry.array_layers
            };
            let (view_type, layer_count) =
                rtv_view_type(rtv.dimension, rtv.array_size, rtv.first_array_slice, total_slices);
            let Ok(view) = self.resources.get_or_create_image_view(
                img_id,
                view_type,
                fmt,
                vk::ImageAspectFlags::COLOR,
                rtv.mip_slice,
                1,
                rtv.first_array_slice,
                layer_count,
                vk::ComponentMapping::default(),
            ) else {
                if use_heap {
                    color_heap.push(null_color_att);
                } else {
                    color_stack[color_count] = null_color_att;
                    color_count += 1;
                }
                continue;
            };
            let att_ext = mip_extent(entry.desc.width as u32, entry.desc.height, rtv.mip_slice);
            extent = Some(match extent {
                Some(cur) => {
                    layers = layers.min(layer_count.max(1));
                    vk::Extent2D {
                        width: cur.width.min(att_ext.width),
                        height: cur.height.min(att_ext.height),
                    }
                }
                None => {
                    layers = layer_count.max(1);
                    att_ext
                }
            });
            let att = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            if use_heap {
                color_heap.push(att);
            } else {
                color_stack[color_count] = att;
                color_count += 1;
            }
        }
        let color_atts: &[vk::RenderingAttachmentInfo<'_>] = if use_heap {
            color_heap.as_slice()
        } else {
            &color_stack[..color_count]
        };
        let mut depth_att = None;
        let mut stencil_att = None;
        if let Some((img_id, dsv)) = slot.depth_target
            && let Some(entry) = self.resources.get_image(img_id)
        {
            let fmt = if dsv.format != DxgiFormat::UNKNOWN {
                dxgi_to_vk_format(dsv.format, true)
            } else {
                entry.vk_format
            };
            let aspect = vk_format_aspect(fmt);
            let (view_type, layer_count) = dsv_view_type(
                dsv.dimension,
                dsv.array_size,
                dsv.first_array_slice,
                entry.array_layers,
            );
            if let Ok(view) = self.resources.get_or_create_image_view(
                img_id,
                view_type,
                fmt,
                aspect,
                dsv.mip_slice,
                1,
                dsv.first_array_slice,
                layer_count,
                vk::ComponentMapping::default(),
            ) {
                let depth_ro = (dsv.flags & 1) != 0;
                let stencil_ro = (dsv.flags & 2) != 0;
                let att_ext = mip_extent(entry.desc.width as u32, entry.desc.height, dsv.mip_slice);
                extent = Some(match extent {
                    Some(cur) => {
                        layers = layers.min(layer_count.max(1));
                        vk::Extent2D {
                            width: cur.width.min(att_ext.width),
                            height: cur.height.min(att_ext.height),
                        }
                    }
                    None => {
                        layers = layer_count.max(1);
                        att_ext
                    }
                });
                if aspect.contains(vk::ImageAspectFlags::DEPTH) {
                    depth_att = Some(
                        vk::RenderingAttachmentInfo::default()
                            .image_view(view)
                            .image_layout(vk::ImageLayout::GENERAL)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(if depth_ro {
                                vk::AttachmentStoreOp::NONE
                            } else {
                                vk::AttachmentStoreOp::STORE
                            }),
                    );
                }
                if aspect.contains(vk::ImageAspectFlags::STENCIL) {
                    stencil_att = Some(
                        vk::RenderingAttachmentInfo::default()
                            .image_view(view)
                            .image_layout(vk::ImageLayout::GENERAL)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(if stencil_ro {
                                vk::AttachmentStoreOp::NONE
                            } else {
                                vk::AttachmentStoreOp::STORE
                            }),
                    );
                }
            }
        }
        let Some(extent) = extent.filter(|e| e.width > 0 && e.height > 0) else {
            return;
        };
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            })
            .layer_count(layers)
            .color_attachments(color_atts);
        if let Some(ref d) = depth_att {
            info = info.depth_attachment(d);
        }
        if let Some(ref s) = stencil_att {
            info = info.stencil_attachment(s);
        }
        crate::prof::inc_begin_rendering();
        if let Some(q_start) = self.prof.begin_scope(slot.buf, slot.queue, false) {
            let pso_raw = slot.bound_gfx_handle.map_or(0, |p| p.index());
            slot.rp_scope = Some((q_start, pso_raw, 0));
        }
        unsafe {
            self.device.raw.cmd_begin_rendering(slot.buf, &info);
            if slot.viewports.is_empty() {
                let default_vp = vk::Viewport {
                    x: 0.0,
                    y: extent.height as f32,
                    width: extent.width as f32,
                    height: -(extent.height as f32),
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                self.device
                    .raw
                    .cmd_set_viewport_with_count(slot.buf, std::slice::from_ref(&default_vp));
                slot.vp_dirty = false;
            } else if slot.vp_dirty {
                self.device
                    .raw
                    .cmd_set_viewport_with_count(slot.buf, &slot.viewports);
                slot.vp_dirty = false;
            }
            if slot.scissors.is_empty() {
                let default_sc = vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                };
                self.device
                    .raw
                    .cmd_set_scissor_with_count(slot.buf, std::slice::from_ref(&default_sc));
                slot.scissor_dirty = false;
            } else if slot.scissor_dirty {
                self.device
                    .raw
                    .cmd_set_scissor_with_count(slot.buf, &slot.scissors);
                slot.scissor_dirty = false;
            }
        }
        slot.rendering_active = true;
        slot.active_render_extent = extent;
        slot.active_render_layers = layers;
        if let Some((q_pool, q_idx, q_flags, begun)) = slot.active_occlusion.as_mut()
            && !*begun
        {
            unsafe {
                self.device
                    .raw
                    .cmd_begin_query(slot.buf, *q_pool, *q_idx, *q_flags);
            }
            *begun = true;
        }
    }

    pub(super) fn flush_gfx_push(&self, slot: &mut CmdListSlot) {
        if !slot.gfx_push_dirty {
            return;
        }
        let Some(info) = slot.bound_gfx else {
            return;
        };
        unsafe {
            self.device.raw.cmd_push_constants(
                slot.buf,
                info.layout,
                vk::ShaderStageFlags::ALL,
                0,
                as_bytes(&slot.gfx_push),
            );
        }
        slot.gfx_push_dirty = false;
        slot.compute_push_dirty = true;
    }

    pub(super) fn flush_compute_push(&self, slot: &mut CmdListSlot) {
        if !slot.compute_push_dirty {
            return;
        }
        let Some(info) = slot.bound_compute else {
            return;
        };
        unsafe {
            self.device.raw.cmd_push_constants(
                slot.buf,
                info.layout,
                vk::ShaderStageFlags::ALL,
                0,
                as_bytes(&slot.compute_push),
            );
        }
        slot.compute_push_dirty = false;
        slot.gfx_push_dirty = true;
    }

    pub fn cmd_barrier(
        &self,
        cmd: CmdListHandle,
        globals: &[GlobalBarrier],
        textures: &[TextureBarrier],
        buffers: &[BufferBarrier],
    ) {
        if globals.is_empty() && textures.is_empty() && buffers.is_empty() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let is_copy = slot.queue == QueueKind::Copy;
        let has_mesh = self.device.ext_mesh_shader.is_some();
        let has_accel = self.device.ext_accel_struct.is_some();
        slot.scratch_mem_barriers.clear();
        slot.scratch_img_barriers.clear();
        slot.scratch_buf_barriers.clear();
        for g in globals {
            let (ss, sa) = mask_for_queue(
                map_sync(g.sync[0], has_mesh, has_accel),
                map_access(g.access[0], g.sync[0], has_accel),
                is_copy,
            );
            let (ds, da) = mask_for_queue(
                map_sync(g.sync[1], has_mesh, has_accel),
                map_access(g.access[1], g.sync[1], has_accel),
                is_copy,
            );
            slot.scratch_mem_barriers.push(
                vk::MemoryBarrier2::default()
                    .src_stage_mask(ss)
                    .src_access_mask(sa)
                    .dst_stage_mask(ds)
                    .dst_access_mask(da),
            );
        }
        if !textures.is_empty()
            && !self.forbid_dedicated_copy_image_op(slot.queue, "cmd_barrier(image)")
        {
            for t in textures {
                let Some(entry) = self.resources.get_image(t.image) else {
                    continue;
                };
                let (ss, sa) = mask_for_queue(
                    map_sync(t.sync[0], has_mesh, has_accel),
                    map_access(t.access[0], t.sync[0], has_accel),
                    is_copy,
                );
                let (ds, da) = mask_for_queue(
                    map_sync(t.sync[1], has_mesh, has_accel),
                    map_access(t.access[1], t.sync[1], has_accel),
                    is_copy,
                );
                let mapped_old = map_layout(t.layout[0], entry.swapchain_owned, false);
                let new_layout = map_layout(t.layout[1], entry.swapchain_owned, true);
                let range = subresource_range_from_barrier(
                    t.sub,
                    entry.aspect,
                    entry.mip_levels,
                    entry.array_layers,
                );
                let old_layout = if t.discard
                    || (entry.swapchain_owned && self.resources.take_swapchain_first_use(t.image))
                {
                    vk::ImageLayout::UNDEFINED
                } else {
                    mapped_old
                };
                slot.scratch_img_barriers.push(
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(ss)
                        .src_access_mask(sa)
                        .dst_stage_mask(ds)
                        .dst_access_mask(da)
                        .old_layout(old_layout)
                        .new_layout(new_layout)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(entry.image)
                        .subresource_range(range),
                );
            }
        }
        for b in buffers {
            let Some(entry) = self.resources.get_buffer(b.buffer) else {
                continue;
            };
            let (ss, sa) = mask_for_queue(
                map_sync(b.sync[0], has_mesh, has_accel),
                map_access(b.access[0], b.sync[0], has_accel),
                is_copy,
            );
            let (ds, da) = mask_for_queue(
                map_sync(b.sync[1], has_mesh, has_accel),
                map_access(b.access[1], b.sync[1], has_accel),
                is_copy,
            );
            let size = if b.size == u64::MAX || b.size == 0 {
                vk::WHOLE_SIZE
            } else {
                b.size
            };
            slot.scratch_buf_barriers.push(
                vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(ss)
                    .src_access_mask(sa)
                    .dst_stage_mask(ds)
                    .dst_access_mask(da)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(entry.buffer)
                    .offset(b.offset)
                    .size(size),
            );
        }
        if slot.scratch_mem_barriers.is_empty()
            && slot.scratch_img_barriers.is_empty()
            && slot.scratch_buf_barriers.is_empty()
        {
            return;
        }
        self.end_rendering_slot(&mut slot);
        let has_all_cmd = (crate::prof::stats_enabled() || self.prof.is_per_cmd_profile_active())
            && (slot.scratch_mem_barriers.iter().any(|b| {
                b.src_stage_mask
                    .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                    || b.dst_stage_mask
                        .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
            }) || slot.scratch_buf_barriers.iter().any(|b| {
                b.src_stage_mask
                    .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                    || b.dst_stage_mask
                        .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
            }) || slot.scratch_img_barriers.iter().any(|b| {
                b.src_stage_mask
                    .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                    || b.dst_stage_mask
                        .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
            }));
        crate::prof::inc_barriers_enh(has_all_cmd);
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        let dep = vk::DependencyInfo::default()
            .memory_barriers(&slot.scratch_mem_barriers)
            .buffer_memory_barriers(&slot.scratch_buf_barriers)
            .image_memory_barriers(&slot.scratch_img_barriers);
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(slot.buf, &dep);
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::BarrierEnh,
            0,
            u32::from(has_all_cmd),
        );
    }

    pub fn cmd_legacy_barriers(&self, cmd: CmdListHandle, barriers: &[LegacyBarrier]) {
        if barriers.is_empty() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let is_copy = slot.queue == QueueKind::Copy;
        let has_mesh = self.device.ext_mesh_shader.is_some();
        let has_accel = self.device.ext_accel_struct.is_some();
        slot.scratch_mem_barriers.clear();
        slot.scratch_buf_barriers.clear();
        slot.scratch_img_barriers.clear();
        let mut has_uav = false;
        let uav_src_stage = vk::PipelineStageFlags2::ALL_GRAPHICS
            | vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::TRANSFER
            | if has_accel {
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
            } else {
                vk::PipelineStageFlags2::empty()
            };
        let uav_src_access = vk::AccessFlags2::SHADER_WRITE
            | vk::AccessFlags2::TRANSFER_WRITE
            | if has_accel {
                vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
            } else {
                vk::AccessFlags2::empty()
            };
        let uav_dst_stage = vk::PipelineStageFlags2::ALL_GRAPHICS
            | vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::TRANSFER
            | vk::PipelineStageFlags2::DRAW_INDIRECT
            | if has_accel {
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
            } else {
                vk::PipelineStageFlags2::empty()
            };
        let uav_dst_access = vk::AccessFlags2::SHADER_READ
            | vk::AccessFlags2::SHADER_WRITE
            | vk::AccessFlags2::TRANSFER_READ
            | vk::AccessFlags2::TRANSFER_WRITE
            | vk::AccessFlags2::INDIRECT_COMMAND_READ
            | if has_accel {
                vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                    | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
            } else {
                vk::AccessFlags2::empty()
            };
        let mut skipped_copy_img = false;
        let probe_class = crate::prof::stats_enabled().then(|| uav_stage_class(&slot));
        let mut probe_global = 0u64;
        let mut probe_buffer = 0u64;
        for b in barriers {
            match *b {
                LegacyBarrier::Uav { buffer: None } => {
                    has_uav = true;
                    probe_global += 1;
                    let (ss, sa) = mask_for_queue(uav_src_stage, uav_src_access, is_copy);
                    let (ds, da) = mask_for_queue(uav_dst_stage, uav_dst_access, is_copy);
                    slot.scratch_mem_barriers.push(
                        vk::MemoryBarrier2::default()
                            .src_stage_mask(ss)
                            .src_access_mask(sa)
                            .dst_stage_mask(ds)
                            .dst_access_mask(da),
                    );
                }
                LegacyBarrier::Uav { buffer: Some(id) } => {
                    if let Some(entry) = self.resources.get_buffer(id) {
                        has_uav = true;
                        probe_buffer += 1;
                        let (ss, sa) = mask_for_queue(uav_src_stage, uav_src_access, is_copy);
                        let (ds, da) = mask_for_queue(uav_dst_stage, uav_dst_access, is_copy);
                        slot.scratch_buf_barriers.push(
                            vk::BufferMemoryBarrier2::default()
                                .src_stage_mask(ss)
                                .src_access_mask(sa)
                                .dst_stage_mask(ds)
                                .dst_access_mask(da)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(entry.buffer)
                                .offset(0)
                                .size(vk::WHOLE_SIZE),
                        );
                    }
                }
                LegacyBarrier::BufferTransition {
                    buffer,
                    before,
                    after,
                } => {
                    if let Some(entry) = self.resources.get_buffer(buffer) {
                        let (ss, sa, _) =
                            legacy_state_to_vk(before, false, has_mesh, has_accel);
                        let (ds, da, _) =
                            legacy_state_to_vk(after, false, has_mesh, has_accel);
                        let (ss, sa) = mask_for_queue(ss, sa, is_copy);
                        let (ds, da) = mask_for_queue(ds, da, is_copy);
                        slot.scratch_buf_barriers.push(
                            vk::BufferMemoryBarrier2::default()
                                .src_stage_mask(ss)
                                .src_access_mask(sa)
                                .dst_stage_mask(ds)
                                .dst_access_mask(da)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(entry.buffer)
                                .offset(0)
                                .size(vk::WHOLE_SIZE),
                        );
                    }
                }
                LegacyBarrier::ImageTransition {
                    image,
                    subresource,
                    before,
                    after,
                } => {
                    if skipped_copy_img {
                        continue;
                    }
                    if self.forbid_dedicated_copy_image_op(slot.queue, "cmd_legacy_barriers(image)")
                    {
                        skipped_copy_img = true;
                        continue;
                    }
                    if let Some(entry) = self.resources.get_image(image) {
                        let (ss, sa, raw_old_layout) = legacy_state_to_vk(
                            before,
                            entry.swapchain_owned,
                            has_mesh,
                            has_accel,
                        );
                        let (ds, da, raw_new_layout) = legacy_state_to_vk(
                            after,
                            entry.swapchain_owned,
                            has_mesh,
                            has_accel,
                        );
                        let new_layout = if raw_new_layout == vk::ImageLayout::UNDEFINED {
                            vk::ImageLayout::GENERAL
                        } else {
                            raw_new_layout
                        };
                        let old_layout = if entry.swapchain_owned
                            && self.resources.take_swapchain_first_use(image)
                        {
                            vk::ImageLayout::UNDEFINED
                        } else {
                            raw_old_layout
                        };
                        let (ss, sa) = mask_for_queue(ss, sa, is_copy);
                        let (ds, da) = mask_for_queue(ds, da, is_copy);
                        let range = if subresource == u32::MAX {
                            vk::ImageSubresourceRange {
                                aspect_mask: entry.aspect,
                                base_mip_level: 0,
                                level_count: entry.mip_levels,
                                base_array_layer: 0,
                                layer_count: entry.array_layers,
                            }
                        } else {
                            let (mip, layer, aspect) = decode_subresource(&entry, subresource);
                            vk::ImageSubresourceRange {
                                aspect_mask: aspect,
                                base_mip_level: mip,
                                level_count: 1,
                                base_array_layer: layer,
                                layer_count: 1,
                            }
                        };
                        slot.scratch_img_barriers.push(
                            vk::ImageMemoryBarrier2::default()
                                .src_stage_mask(ss)
                                .src_access_mask(sa)
                                .dst_stage_mask(ds)
                                .dst_access_mask(da)
                                .old_layout(old_layout)
                                .new_layout(new_layout)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .image(entry.image)
                                .subresource_range(range),
                        );
                    }
                }
            }
        }
        if let Some(class) = probe_class {
            if probe_global != 0 {
                UAV_GLOBAL_BY_CLASS[class].fetch_add(probe_global, Ordering::Relaxed);
            }
            if probe_buffer != 0 {
                UAV_BUFFER_TOTAL.fetch_add(probe_buffer, Ordering::Relaxed);
            }
            if probe_global != 0 || probe_buffer != 0 {
                log_uav_probe_throttled();
            }
        }
        if slot.scratch_mem_barriers.is_empty()
            && slot.scratch_buf_barriers.is_empty()
            && slot.scratch_img_barriers.is_empty()
        {
            return;
        }
        self.end_rendering_slot(&mut slot);
        if has_uav {
            crate::prof::inc_barriers_leg_uav();
        } else {
            crate::prof::inc_barriers_leg_other();
        }
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        let dep = vk::DependencyInfo::default()
            .memory_barriers(&slot.scratch_mem_barriers)
            .buffer_memory_barriers(&slot.scratch_buf_barriers)
            .image_memory_barriers(&slot.scratch_img_barriers);
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(slot.buf, &dep);
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            if has_uav {
                StampKind::BarrierLegUav
            } else {
                StampKind::BarrierLegOther
            },
            0,
            barriers.len() as u32,
        );
    }
}

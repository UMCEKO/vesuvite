#[allow(unused_imports)]
use super::*;

impl State {
    pub(super) fn clear_built_tables(&mut self) {
        self.built_tables.clear();
        self.built_table_words.clear();
        self.built_table_slots.clear();
    }

    pub(super) fn invalidate_binds(&mut self) {
        self.last_bind[0].invalidate();
        self.last_bind[1].invalidate();
    }

    pub(crate) fn tables_done(&mut self) {
        self.overflow_slots.clear();
        self.half_twin_slots.clear();
        self.cbv_slots.clear();
        self.tlas_slots.clear();
        self.seen_refresh_ro.clear();
        self.seen_refresh_rw.clear();
        self.seen_refresh_list_id = 0;
        self.seen_refresh_seq = 0;
        self.clear_built_tables();
        self.failed_mirrors.clear();
        self.bda_local.clear();
        self.memo.clear();
        self.last_bind[0].clear();
        self.last_bind[1].clear();
        self.vb_bound = None;
        self.ib_bound = None;
        self.vb_shadows.clear();
        self.ib_shadow = None;
        self.scratch_heap_shadows.clear();
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        self.clear();
        self.pipeline = pipeline as usize;
    }

    pub(crate) fn clear(&mut self) {
        self.tables_done();
        self.pipeline = 0;
        self.heaps = [0; 2];
        self.graphics_roots.clear();
        self.compute_roots.clear();
        self.table_described[0].clear();
        self.table_described[1].clear();
        self.table_fill_gens.clear();
        self.vertex_buffers.clear();
        self.index_buffer = None;
        self.targets.clear();
        self.depth = 0;
        self.target_views.clear();
        self.depth_view = None;
        self.target_resources.clear();
        self.depth_resource = 0;
        self.depth_state = 0;
        self.targets_noted = false;
        self.topology = 0;
        self.quad_mask = None;
        self.viewports.clear();
        self.scissors.clear();
        self.blend_factor = None;
        self.stencil_ref = None;
        self.depth_bounds = None;
        self.bound_pipeline = [None; 2];
        self.bound_heaps = false;
        self.upload_blocks.clear();
        self.group_base = 0;
    }

    pub(super) fn quad_bits(&self, samples: u32) -> u32 {
        let Some(mask) = self.quad_mask else { return 0xf };
        let lane = if samples >= 16 { 0xffffu64 } else { (1u64 << samples.max(1)) - 1 };
        u32::from(mask & lane != 0)
            | (u32::from((mask >> 16) & lane != 0) << 1)
            | (u32::from((mask >> 32) & lane != 0) << 2)
            | (u32::from((mask >> 48) & lane != 0) << 3)
    }

    pub(super) fn masked_out(&self) -> bool {
        if self.quad_mask.is_none() {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else { return false };
        if self.quad_bits(p.samples) != 0 {
            return false;
        }
        !p.stages.first().is_some_and(|s| s.translated().stores || s.translated().stores_images)
    }

    pub(crate) fn upload_block(&mut self, at: u64, len: u64) {
        if len > 0 {
            self.upload_blocks.push(UploadBlock { start: at, len, copy: None });
            self.clear_built_tables();
            self.invalidate_binds();
            self.vb_bound = None;
            self.ib_bound = None;
        }
    }

    pub(super) fn in_upload_block(&self, address: u64) -> bool {
        self.upload_blocks.iter().any(|b| b.start <= address && address - b.start < b.len)
    }

    pub(super) fn upload_view(&mut self, list: &HostList, address: u64) -> Option<(u64, u64)> {
        let block = self
            .upload_blocks
            .iter_mut()
            .find(|b| b.start <= address && address - b.start < b.len)?;
        if block.copy.is_none() {
            let h = crate::host::host()?;
            let (buf, ptr) = h.upload_buffer(MemoryPool::Upload, block.len.max(16))?;
            let gpu = h.backend().buffer_gpu_address(buf);
            list.defer_fill(ptr, block.start as *const u8, block.len as usize, crate::host::StepFrom::FillUpload);
            list.hold(Box::new(RetireBuf(buf)));
            block.copy = Some((buf, gpu));
        }
        let (_, gpu) = block.copy?;
        let into = address - block.start;
        Some((gpu + into, block.len - into))
    }

    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        if let Some(backend) = crate::backend::backend() {
            let host_topo = match topology {
                RECTANGLES | QUADS | TRIANGLE_FAN | LINE_LOOP | QUAD_STRIP | 32 => 4,
                other => other,
            };
            backend.cmd_set_primitive_topology(list.list, host_topo);
        }
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
        self.quad_mask = None;
    }

    pub(crate) fn set_quad_mask(&mut self, mask: u64) {
        self.quad_mask = Some(mask);
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let mut next = [0usize; 2];
        for (i, &h) in heaps.iter().take(2).enumerate() {
            next[i] = h as usize;
        }
        if self.heaps != next {
            self.clear_built_tables();
            self.heaps = next;
        }
        self.bound_heaps = false;
        self.invalidate_binds();
    }

    pub(super) fn roots_mut(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute { &mut self.compute_roots } else { &mut self.graphics_roots }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        let idx = slot as usize;
        let bind_idx = usize::from(compute);
        let desc_slots = &mut self.table_described[bind_idx];
        if desc_slots.len() <= idx {
            desc_slots.resize(idx + 1, (0, crate::tablefill::Described::None));
        }
        let at = &mut desc_slots[idx];
        let mut changed = false;
        if let Some(layout) = crate::tablefill::noted(handle) {
            self.fill_gen = self.fill_gen.wrapping_add(1);
            if self.fill_gen == 0 {
                self.fill_gen = 1;
            }
            self.table_fill_gens.insert(handle, self.fill_gen);
            *at = (handle, crate::tablefill::Described::Transient(layout));
            changed = true;
        } else if at.0 != handle || at.1 == crate::tablefill::Described::None {
            *at = (handle, crate::tablefill::unfilled(handle));
            changed = true;
        }
        let roots = self.roots_mut(compute);
        if roots.len() <= idx {
            roots.resize_with(idx + 1, Root::default);
        }
        if !matches!(roots[idx], Root::Table(prev) if prev == handle) {
            roots[idx] = Root::Table(handle);
            changed = true;
        }
        if changed {
            self.last_bind[bind_idx].invalidate();
        }
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64, size: u64) {
        let bind_idx = usize::from(compute);
        let roots = self.roots_mut(compute);
        let idx = slot as usize;
        if roots.len() <= idx {
            roots.resize_with(idx + 1, Root::default);
        }
        if !matches!(roots[idx], Root::View(a, s) if a == address && s == size) {
            roots[idx] = Root::View(address, size);
            self.last_bind[bind_idx].invalidate();
        }
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let bind_idx = usize::from(compute);
        let roots = self.roots_mut(compute);
        let idx = slot as usize;
        if roots.len() <= idx {
            roots.resize_with(idx + 1, Root::default);
        }
        let mut changed = false;
        let buf = match &mut roots[idx] {
            Root::Constants(v) => v,
            other => {
                changed = true;
                *other = Root::Constants(Vec::new());
                let Root::Constants(v) = other else { unreachable!() };
                v
            }
        };
        let start = offset as usize;
        let end = start + values.len();
        if buf.len() < end {
            buf.resize(end, 0);
            changed = true;
        }
        if &buf[start..end] != values {
            buf[start..end].copy_from_slice(values);
            changed = true;
        }
        if changed {
            self.last_bind[bind_idx].invalidate();
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        let end = start as usize + views.len();
        let mut changed = false;
        if self.vertex_buffers.len() < end {
            self.vertex_buffers.resize(end, None);
            changed = true;
        }
        for (i, &v) in views.iter().enumerate() {
            let next = if v.address != 0 && v.size != 0 { Some(v) } else { None };
            let slot = &mut self.vertex_buffers[start as usize + i];
            if *slot != next {
                *slot = next;
                changed = true;
            }
        }
        if changed {
            self.vb_bound = None;
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let s = (start as usize).min(self.vertex_buffers.len());
        let end = (start as usize + count as usize).min(self.vertex_buffers.len());
        let mut changed = false;
        for slot in &mut self.vertex_buffers[s..end] {
            if slot.is_some() {
                *slot = None;
                changed = true;
            }
        }
        if changed {
            self.vb_bound = None;
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let next = view.copied().filter(|v| v.address != 0 && v.size != 0);
        if self.index_buffer != next {
            self.index_buffer = next;
            self.ib_bound = None;
        }
    }

    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        self.targets.clear();
        self.targets.extend_from_slice(handles);
        self.depth = depth;
        self.apply_targets(list);
    }

    pub(super) fn apply_targets(&mut self, list: &HostList) {
        self.targets_noted = false;
        self.target_resources.clear();
        self.depth_resource = 0;
        self.depth_state = DEPTH_WRITE;
        let Some(backend) = crate::backend::backend() else { return };
        const NULL_IMG: larp_gpu_abi::ImageId = larp_gpu_abi::ImageId::from_parts(u32::MAX, u32::MAX);
        self.target_views.clear();
        let mut active = 0usize;
        for (i, &h) in self.targets.iter().enumerate() {
            if let Some((img, desc)) = crate::descriptor::host_rtv(h) {
                if let Some(record) = crate::descriptor::rtv_record(h)
                    && !record.resource.is_null()
                {
                    self.target_resources.push(record.resource as usize);
                }
                self.target_views.push((img, desc));
                active = i + 1;
            } else {
                self.target_views.push((NULL_IMG, larp_gpu_abi::RtvDesc::default()));
            }
        }
        self.target_views.truncate(active);
        let depth = if self.depth != 0 {
            if let Some(record) = crate::descriptor::dsv_record(self.depth)
                && let Some(image) = crate::resource::host_resource(record.resource)
            {
                let dsv = record.depth_desc();
                self.depth_resource = record.resource as usize;
                self.depth_state = linux_depth_state(backend, image, dsv.as_ref());
                dsv.map(|d| (image, d))
            } else {
                None
            }
        } else {
            None
        };
        self.depth_view = depth;
        backend.cmd_set_render_targets(list.list, &self.target_views, self.depth_view);
        if crate::capture::dump_frame_active() {
            for &(img, ref rtv) in &self.target_views {
                if img == NULL_IMG {
                    continue;
                }
                let desc = backend.image_desc(img);
                if desc.sample_desc.count <= 1 && desc.width > 0 && desc.height > 0 {
                    let fmt = if rtv.format.0 != 0 { rtv.format } else { desc.format };
                    list.note_dump_target(img, desc.width as u32, desc.height, fmt, format!("rtv-f{}", fmt.0));
                }
            }
        }
    }

    pub(crate) fn set_viewports(&mut self, list: &HostList, vps: &[Viewport]) {
        self.viewports.clear();
        self.viewports.extend_from_slice(vps);
        viewports(list, vps);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[Rect]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend_factor = factor.copied();
        blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil_ref = Some(reference);
        stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some((min, max));
        depth_bounds(list, min, max);
    }

    pub(crate) fn host_compute_lost(&mut self) {
        self.bound_pipeline = [None; 2];
        self.bound_heaps = false;
        self.seen_refresh_ro.clear();
        self.seen_refresh_rw.clear();
        self.clear_built_tables();
        self.failed_mirrors.clear();
        self.invalidate_binds();
    }

    pub(crate) fn replay(&mut self, list: &HostList) {
        self.tables_done();
        self.targets_noted = false;
        for b in &mut self.upload_blocks {
            b.copy = None;
        }
        self.set_again(list);
    }

    pub(crate) fn after_foreign(&mut self, list: &HostList) {
        self.tlas_slots.clear();
        self.seen_refresh_ro.clear();
        self.seen_refresh_rw.clear();
        self.seen_refresh_list_id = 0;
        self.seen_refresh_seq = 0;
        self.clear_built_tables();
        self.failed_mirrors.clear();
        self.bda_local.clear();
        self.set_again(list);
    }
}

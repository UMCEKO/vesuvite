#[allow(unused_imports)]
use super::*;

pub(super) const WIDE_FROM: usize = 4;

pub(super) type RunGathered = Arc<dyn Fn(Gathered) + Send + Sync>;

pub(super) struct Gathered {
    pub(super) shadow: Arc<crate::shadow::Shadow>,
    pub(super) ops: Vec<(bool, usize, usize)>,
}

#[derive(Default)]
pub(super) struct RefreshBatch {
    gathered: Vec<Gathered>,
    index: FastMap<usize, usize>,
}

fn run_gathered(gathered: Gathered) {
    for (exact, addr, len) in gathered.ops {
        if exact {
            gathered.shadow.take_exact(&[(addr, addr.saturating_add(len))]);
        } else {
            gathered.shadow.update(addr, len);
        }
    }
}

fn run_title_step(step: &LinuxStep) {
    match step {
        LinuxStep::Copy(dst, src, len) => copy_mapped(*dst as *mut u8, *src as *const u8, *len, true),
        LinuxStep::Fill(dst, src, len) => copy_mapped(*dst as *mut u8, *src as *const u8, *len, false),
        LinuxStep::GpuWrite(shadow, addr, len) => {
            shadow.writing(*addr, *len);
        }
        LinuxStep::Refresh(..) | LinuxStep::Exact(..) => {}
    }
}

impl RefreshBatch {
    fn add(&mut self, shadow: &Arc<crate::shadow::Shadow>, exact: bool, addr: usize, len: usize) {
        let key = Arc::as_ptr(shadow) as usize;
        let at = *self.index.entry(key).or_insert_with(|| {
            self.gathered.push(Gathered { shadow: shadow.clone(), ops: Vec::new() });
            self.gathered.len() - 1
        });
        self.gathered[at].ops.push((exact, addr, len));
    }

    fn flush_one(&mut self, shadow: &Arc<crate::shadow::Shadow>, run: &RunGathered) {
        let Some(at) = self.index.remove(&(Arc::as_ptr(shadow) as usize)) else {
            return;
        };
        let gathered = self.gathered.swap_remove(at);
        if let Some(moved) = self.gathered.get(at) {
            self.index.insert(Arc::as_ptr(&moved.shadow) as usize, at);
        }
        run(gathered);
    }

    pub(super) fn flush(&mut self, run: &RunGathered) {
        self.index.clear();
        if self.gathered.len() >= WIDE_FROM {
            let jobs: Vec<Box<dyn FnOnce() + Send>> = self
                .gathered
                .drain(..)
                .map(|gathered| {
                    let run = run.clone();
                    Box::new(move || run(gathered)) as Box<dyn FnOnce() + Send>
                })
                .collect();
            crate::shadow::wide_run(jobs);
        } else {
            for gathered in self.gathered.drain(..) {
                run(gathered);
            }
        }
    }

    pub(super) fn step(&mut self, step: &LinuxStep, run: &RunGathered, title_step: &mut impl FnMut(&LinuxStep)) {
        match step {
            LinuxStep::Refresh(shadow, addr, len, _ask) => self.add(shadow, false, *addr, *len),
            LinuxStep::Exact(shadow, addr, len, _ask) => self.add(shadow, true, *addr, *len),
            LinuxStep::GpuWrite(shadow, ..) => {
                self.flush_one(shadow, run);
                title_step(step);
            }
            LinuxStep::Copy(..) | LinuxStep::Fill(..) => {
                self.flush(run);
                title_step(step);
            }
        }
    }
}

fn run_lists_before_submit(lists: &[&HostList], run: &RunGathered, title_step: &mut impl FnMut(&LinuxStep)) {
    let mut batch = RefreshBatch::default();
    for l in lists {
        let d = l.deferred.lock().unwrap_or_else(|e| e.into_inner());
        if !d.work.is_empty() {
            batch.flush(run);
            for f in &d.work {
                f();
            }
        }
        for step in &d.steps {
            batch.step(step, run, title_step);
        }
    }
    batch.flush(run);
}

pub(super) fn run_before_submit_batch(lists: &[&HostList]) {
    run_lists_before_submit(lists, &(Arc::new(run_gathered) as RunGathered), &mut run_title_step);
}

impl HostList {
    pub(super) fn layouts_submitted(&self) {
        let d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        for (copy, sub, layout) in &d.entries {
            copy.set_layout(*sub, *layout);
        }
    }

    pub(super) fn take_for_flight(&self, dst: &mut InFlightSubmit) {
        let submission = dst.submission;
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        dst._held.append(&mut d.held);
        let dyn_slots = std::mem::take(&mut d.dyn_slots);
        if !dyn_slots.0.is_empty() {
            dst._dyn_slots.push(dyn_slots);
        }
        if !d.copies_held.is_empty() {
            for sh in d.copies_held.values() {
                sh.note_read_in(submission);
            }
            dst._copies_held.push(std::mem::take(&mut d.copies_held));
        }
        if !d.textures_held.is_empty() {
            dst._textures_held.push(std::mem::take(&mut d.textures_held));
        }
        if !d.twins_held.is_empty() {
            dst._twins_held.push(std::mem::take(&mut d.twins_held));
        }
        if !d.open_objects.is_empty() {
            dst._open_objects.push(std::mem::take(&mut d.open_objects));
        }
        if !d.wrote.is_empty() {
            dst._wrote.push(std::mem::take(&mut d.wrote));
        }
        d.use_class.reuse();
        if !d.readbacks.is_empty() {
            dst._readbacks.push(std::mem::take(&mut d.readbacks));
        }
        if !d.entries.is_empty() {
            dst._entries.push(std::mem::take(&mut d.entries));
        }
        dst.backs.append(&mut d.backs);
        dst.writes.append(&mut d.writes);
        dst.texture_backs.append(&mut d.texture_backs);
        dst.readback_backs.append(&mut d.readback_backs);
        for step in d.steps.drain(..) {
            match step {
                LinuxStep::GpuWrite(sh, a, l) => dst.gpu_writes.push((sh, a, l)),
                LinuxStep::Refresh(sh, _, _, _) | LinuxStep::Exact(sh, _, _, _) => {
                    sh.note_read_in(submission);
                    dst._step_shadows.push(sh);
                }
                LinuxStep::Copy(_, _, _) | LinuxStep::Fill(_, _, _) => {}
            }
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn barrier_marks(&self) -> std::sync::MutexGuard<'_, crate::barriers::Marks> {
        self.barrier_marks.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, _line: impl FnOnce() -> String) {}

    pub(crate) fn stated(
        &self,
        texture: &Arc<crate::resource::HostTexture>,
        sub: [u32; 6],
        after: u32,
        _written: bool,
    ) {
        self.untouched.store(false, Ordering::Relaxed);
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .push((texture.clone(), sub, after));
    }

    pub(super) fn sub_planes(sub: [u32; 6], mips: u32, slices: u32) -> (bool, bool) {
        if sub[1] == 0 {
            if sub[0] == u32::MAX {
                return (true, true);
            }
            let plane = sub[0] / (mips * slices).max(1);
            return (plane == 0, plane == 1);
        }
        let (first_plane, num_planes) = (sub[4], sub[5]);
        if num_planes == 0 {
            return (true, true);
        }
        (first_plane == 0, first_plane <= 1 && first_plane.saturating_add(num_planes) >= 2)
    }

    pub(super) fn twin_copy(
        &self,
        depth: &Arc<crate::resource::HostTexture>,
        twin: &Arc<crate::resource::Twin>,
        sub: [u32; 6],
        colour: bool,
    ) -> bool {
        use larp_gpu_abi::{
            BarrierAccess, BarrierLayout, BarrierSync, LegacyBarrier, PlacedSubresourceFootprint, ResourceState,
            TextureBarrier, TextureCopyLocation,
        };
        let Some(backend) = crate::backend::backend() else { return false };
        let [mips, slices, _] = depth.shape();
        if twin.through.is_some() && !Self::sub_planes(sub, mips, slices).1 {
            return false;
        }
        self.untouched.store(false, Ordering::Relaxed);
        self.holds_twin(twin);
        let copy_state = if colour { ResourceState::COPY_DEST.0 } else { ResourceState::COPY_SOURCE.0 };
        let depth_barrier = TextureBarrier {
            sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
            access: [
                BarrierAccess::COMMON.0,
                if colour { BarrierAccess::COPY_SOURCE.0 } else { BarrierAccess::COPY_DEST.0 },
            ],
            layout: [BarrierLayout::COMMON.0, BarrierLayout::COMMON.0],
            image: depth.image,
            sub: crate::barriers::WHOLE,
            discard: false,
        };
        backend.cmd_barrier(self.list, &[], &[depth_barrier], &[]);
        backend.cmd_legacy_barriers(
            self.list,
            &[LegacyBarrier::ImageTransition {
                image: twin.colour.image,
                subresource: u32::MAX,
                before: ResourceState::UNORDERED_ACCESS.0,
                after: copy_state,
            }],
        );
        crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
        if colour && twin.plane.is_some() {
            crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
        }
        let (from, to) = if colour { (depth.image, twin.colour.image) } else { (twin.colour.image, depth.image) };
        let whole = sub == crate::barriers::WHOLE;
        if let Some(through) = twin.through {
            let desc = backend.image_desc(depth.image);
            let planes = mips * slices;
            let mut rows = vec![PlacedSubresourceFootprint::default(); planes as usize];
            backend.copyable_footprints(&desc, planes, planes, 0, &mut rows);
            let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
            for (i, row) in rows.iter().enumerate() {
                let dst = TextureCopyLocation::PlacedFootprint { buffer: through, footprint: *row };
                let src = TextureCopyLocation::SubresourceIndex { image: from, subresource: first_from + i as u32 };
                backend.cmd_copy_texture_region(self.list, &dst, [0, 0, 0], &src, None);
            }
            backend.cmd_legacy_barriers(
                self.list,
                &[LegacyBarrier::BufferTransition {
                    buffer: through,
                    before: ResourceState::COPY_DEST.0,
                    after: ResourceState::COPY_SOURCE.0,
                }],
            );
            for (i, row) in rows.iter().enumerate() {
                let dst = TextureCopyLocation::SubresourceIndex { image: to, subresource: first_to + i as u32 };
                let src = TextureCopyLocation::PlacedFootprint { buffer: through, footprint: *row };
                backend.cmd_copy_texture_region(self.list, &dst, [0, 0, 0], &src, None);
            }
            backend.cmd_legacy_barriers(
                self.list,
                &[LegacyBarrier::BufferTransition {
                    buffer: through,
                    before: ResourceState::COPY_SOURCE.0,
                    after: ResourceState::COPY_DEST.0,
                }],
            );
        } else if whole {
            backend.cmd_copy_image_whole(self.list, to, from);
        } else if sub[1] == 0 {
            let dst = TextureCopyLocation::SubresourceIndex { image: to, subresource: sub[0] };
            let src = TextureCopyLocation::SubresourceIndex { image: from, subresource: sub[0] };
            backend.cmd_copy_texture_region(self.list, &dst, [0, 0, 0], &src, None);
        } else {
            for slice in sub[2]..sub[2].saturating_add(sub[3]).min(slices) {
                for mip in sub[0]..sub[0].saturating_add(sub[1]).min(mips) {
                    let index = mip + slice * mips;
                    let dst = TextureCopyLocation::SubresourceIndex { image: to, subresource: index };
                    let src = TextureCopyLocation::SubresourceIndex { image: from, subresource: index };
                    backend.cmd_copy_texture_region(self.list, &dst, [0, 0, 0], &src, None);
                }
            }
        }
        backend.cmd_legacy_barriers(
            self.list,
            &[LegacyBarrier::ImageTransition {
                image: twin.colour.image,
                subresource: u32::MAX,
                before: copy_state,
                after: ResourceState::UNORDERED_ACCESS.0,
            }],
        );
        true
    }

    pub(crate) fn twin_in(
        &self,
        texture: &Arc<crate::resource::HostTexture>,
        twin: &Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) {
        if self.twin_copy(texture, twin, sub, true) {
            #[cfg(feature = "diagnostics")]
            crate::barriers::stats::add(crate::barriers::stats::TWINS_IN, 1);
        }
    }

    pub(crate) fn twin_out(
        &self,
        texture: &Arc<crate::resource::HostTexture>,
        twin: &Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) {
        use larp_gpu_abi::{LegacyBarrier, ResourceState};
        let [mips, slices, _] = texture.shape();
        let (covers_depth, _) = Self::sub_planes(sub, mips, slices);
        if twin.colour_written.swap(false, Ordering::AcqRel) {
            let copied = self.twin_copy(texture, twin, sub, false);
            if copied {
                #[cfg(feature = "diagnostics")]
                crate::barriers::stats::add(crate::barriers::stats::TWINS_OUT, 1);
            }
        }
        if !covers_depth {
            return;
        }
        let Some(plane) = &twin.plane else { return };
        if !twin.plane_written.swap(false, Ordering::AcqRel) {
            return;
        }
        let Some(backend) = crate::backend::backend() else { return };
        self.untouched.store(false, Ordering::Relaxed);
        self.holds_twin(twin);
        let (first_mip, mip_count, first_slice, slice_count) = if sub == crate::barriers::WHOLE {
            (0, mips.max(1), 0, slices.max(1))
        } else if sub[1] == 0 {
            let m = mips.max(1);
            (sub[0] % m, 1, (sub[0] / m) % slices.max(1), 1)
        } else {
            let fm = sub[0].min(mips.saturating_sub(1));
            let mc = sub[0].saturating_add(sub[1]).min(mips).saturating_sub(fm).max(1);
            let fs = sub[2].min(slices.saturating_sub(1));
            let sc = sub[2].saturating_add(sub[3]).min(slices).saturating_sub(fs).max(1);
            (fm, mc, fs, sc)
        };
        let depth_desc = backend.image_desc(texture.image);
        let plane_desc = backend.image_desc(plane.image);
        let sixteen_bit_steps = plane_desc.format.0 == 53;
        let depth_format = DxgiFormat(match depth_desc.format.0 {
            44 => 45,
            19 => 20,
            typed => typed,
        });
        crate::query::outside(self, || {
            let [write, back] = crate::barriers::depth_written(texture);
            crate::barriers::record_textures(self.list, &[write]);
            backend.cmd_legacy_barriers(
                self.list,
                &[LegacyBarrier::ImageTransition {
                    image: plane.image,
                    subresource: u32::MAX,
                    before: ResourceState::UNORDERED_ACCESS.0,
                    after: ResourceState::PIXEL_SHADER_RESOURCE.0,
                }],
            );
            backend.cmd_draw_depth_plane_sub(
                self.list,
                plane.image,
                texture.image,
                depth_format,
                sixteen_bit_steps,
                first_mip,
                mip_count,
                first_slice,
                slice_count,
            );
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
            backend.cmd_legacy_barriers(
                self.list,
                &[LegacyBarrier::ImageTransition {
                    image: plane.image,
                    subresource: u32::MAX,
                    before: ResourceState::PIXEL_SHADER_RESOURCE.0,
                    after: ResourceState::UNORDERED_ACCESS.0,
                }],
            );
            crate::barriers::record_textures(self.list, &[back]);
        });
        self.pass_state.store(true, Ordering::Relaxed);
    }

    pub(crate) fn pass_state_left(&self) -> bool {
        self.pass_state.load(Ordering::Relaxed) && self.pass_state.swap(false, Ordering::Relaxed)
    }
}

use super::*;

impl DescriptorManager {
    pub fn new(device: Arc<VkDevice>, resources: Arc<ResourceStore>) -> BackendResult<Self> {
        let view_slots = if device.caps.view_heap_limit > 0 {
            device.caps.view_heap_limit
        } else {
            MAX_VIEW_SLOTS_PORTABLE
        };

        let mut bind_flags =
            vk::DescriptorBindingFlags::UPDATE_AFTER_BIND | vk::DescriptorBindingFlags::PARTIALLY_BOUND;
        if device.has_update_unused_while_pending {
            bind_flags |= vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING;
        }

        let sampler_slots = if device.max_sampler_descriptors > 0 {
            MAX_SAMPLER_SLOTS.min(device.max_sampler_descriptors)
        } else {
            MAX_SAMPLER_SLOTS
        };
        let tlas_type = if device.has_ray_query {
            vk::DescriptorType::ACCELERATION_STRUCTURE_KHR
        } else {
            vk::DescriptorType::STORAGE_BUFFER
        };
        let tlas_count = if device.has_ray_query {
            view_slots.min(device.max_accel_descriptors.max(1))
        } else {
            1
        };
        let tlas_needs_serial = device.has_ray_query && !device.has_accel_update_after_bind;
        let tlas_flags = if tlas_needs_serial {
            bind_flags & !vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
        } else {
            bind_flags
        };

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_SAMPLED_IMAGE)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_STORAGE_IMAGE)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_STORAGE_BUFFER)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_UNIFORM_TEXEL)
                .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_SAMPLER_HEAP)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(sampler_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_TLAS)
                .descriptor_type(tlas_type)
                .descriptor_count(tlas_count)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_STORAGE_TEXEL)
                .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
        ];
        let binding_flags = [
            bind_flags, bind_flags, bind_flags, bind_flags, bind_flags, tlas_flags, bind_flags,
        ];
        let mut flags_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(&bindings)
            .push_next(&mut flags_info);

        let set0_layout = unsafe {
            device
                .raw
                .create_descriptor_set_layout(&layout_info, None)
                .map_err(|e| vk_err("create set0 descriptor set layout", e))?
        };

        let bindings_per_set = total_bindings_per_set(view_slots, sampler_slots, tlas_count);
        let lat_env = std::env::var("LARP_FRAME_LATENCY").ok();
        let sync_env = std::env::var("LARP_SYNC_MODE").ok();
        let requested_sets = requested_frame_set_count(lat_env.as_deref(), sync_env.as_deref());
        let max_uab = device.max_update_after_bind_descriptors();
        let frame_set_count = clamp_frame_set_count(requested_sets, bindings_per_set, max_uab);
        if frame_set_count < requested_sets {
            tracing::warn!(
                target: "larp_gpu_vk::descriptors",
                requested = requested_sets,
                clamped = frame_set_count,
                bindings_per_set,
                max_uab_descriptors = max_uab,
                "clamping set0 frame buffering to fit maxUpdateAfterBindDescriptorsInAllPools"
            );
        }

        let mut pool_sizes = vec![
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(view_slots.saturating_mul(frame_set_count)),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(view_slots.saturating_mul(frame_set_count)),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(
                    (view_slots + if device.has_ray_query { 0 } else { 1 })
                        .saturating_mul(frame_set_count),
                ),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                .descriptor_count(view_slots.saturating_mul(frame_set_count)),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(sampler_slots.saturating_mul(frame_set_count)),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                .descriptor_count(view_slots.saturating_mul(frame_set_count)),
        ];
        if device.has_ray_query {
            pool_sizes.push(
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(tlas_count.saturating_mul(frame_set_count)),
            );
        }

        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(frame_set_count)
            .pool_sizes(&pool_sizes);
        let set0_pool = unsafe {
            device
                .raw
                .create_descriptor_pool(&pool_info, None)
                .map_err(|e| {
                    device.raw.destroy_descriptor_set_layout(set0_layout, None);
                    vk_err("create set0 descriptor pool", e)
                })?
        };

        let layouts = vec![set0_layout; frame_set_count as usize];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(set0_pool)
            .set_layouts(&layouts);
        let allocated_sets = unsafe {
            device
                .raw
                .allocate_descriptor_sets(&alloc_info)
                .map_err(|e| {
                    device.raw.destroy_descriptor_pool(set0_pool, None);
                    device.raw.destroy_descriptor_set_layout(set0_layout, None);
                    vk_err("allocate set0 descriptor sets", e)
                })?
        };

        let empty_info = vk::DescriptorSetLayoutCreateInfo::default();
        let empty_set_layout = unsafe {
            device
                .raw
                .create_descriptor_set_layout(&empty_info, None)
                .map_err(|e| {
                    device.raw.destroy_descriptor_pool(set0_pool, None);
                    device.raw.destroy_descriptor_set_layout(set0_layout, None);
                    vk_err("create empty descriptor set layout", e)
                })?
        };

        let null_res = match create_null_resources(&resources) {
            Ok(res) => res,
            Err(err) => {
                unsafe {
                    device.raw.destroy_descriptor_set_layout(empty_set_layout, None);
                    device.raw.destroy_descriptor_pool(set0_pool, None);
                    device.raw.destroy_descriptor_set_layout(set0_layout, None);
                }
                return Err(err);
            }
        };

        let mask_len = if frame_set_count > 1 {
            view_slots.max(sampler_slots) as usize
        } else {
            0
        };
        let set0_handles: Box<[vk::DescriptorSet]> = allocated_sets.iter().copied().collect();
        let entries: Vec<FrameSet> = allocated_sets
            .into_iter()
            .map(|set| FrameSet {
                set,
                open_lists: 0,
                pending: Vec::new(),
                dirty_mask: vec![0u8; mask_len].into_boxed_slice(),
                dirty: Vec::new(),
            })
            .collect();

        let mgr = Self {
            device,
            resources,
            null_res,
            set0_layout,
            set0_pool,
            set0_handles,
            sets: Mutex::new(FrameSets {
                current: 0,
                entries,
                scratch_copies: Vec::new(),
                writes: 0,
                replayed: 0,
                flip_waits: 0,
                flip_skips: 0,
            }),
            slot_stripes: make_slot_stripes(),
            tlas_needs_serial,
            tlas_gate: RwLock::new(()),
            direct_writes: AtomicU64::new(0),
            empty_set_layout,
            view_slots,
            tlas_slots: tlas_count,
            sampler_slots,
            warn_budget: AtomicU32::new(16),
            samplers: RwLock::new(HashMap::new()),
            static_sampler_sets: RwLock::new(HashMap::new()),
            static_sampler_pools: Mutex::new(Vec::new()),
            pipeline_layouts: RwLock::new(HashMap::new()),
            heaps: RwLock::new(HashMap::new()),
            next_heap_id: AtomicU32::new(1),
            tlas_by_va: RwLock::new(HashMap::new()),
        };

        // Pre-populate all sampler heap slots with a linear-clamp fallback matching host.rs.
        let fallback_desc = SamplerDesc {
            filter: 0x15,
            address_u: 3,
            address_v: 3,
            address_w: 3,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: [0.0; 4],
            min_lod: 0.0,
            max_lod: f32::MAX,
        };
        let fallback_sampler = mgr.get_or_create_sampler(&fallback_desc)?;
        let img_infos = vec![
            vk::DescriptorImageInfo::default().sampler(fallback_sampler);
            sampler_slots as usize
        ];
        for &set in mgr.set0_handles.iter() {
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(BIND_SAMPLER_HEAP)
                .dst_array_element(0)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&img_infos);
            unsafe {
                mgr.device.raw.update_descriptor_sets(&[write], &[]);
            }
            mgr.write_all_null_views_target(NullWriteTarget::InitSet(set), 0);
            if view_slots > 1 {
                mgr.write_all_null_views_target(NullWriteTarget::InitSet(set), view_slots - 1);
            }
            if mgr.device.has_ray_query
                && mgr.device.has_robustness2
                && tlas_count > 1
                && tlas_count != view_slots
            {
                let accels = [vk::AccelerationStructureKHR::null()];
                let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                    .acceleration_structures(&accels);
                let tlas_write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(BIND_TLAS)
                    .dst_array_element(tlas_count - 1)
                    .descriptor_count(1)
                    .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .push_next(&mut as_write);
                unsafe {
                    mgr.device.raw.update_descriptor_sets(&[tlas_write], &[]);
                }
            }
        }

        tracing::info!(
            target: "larp_gpu_vk::descriptors",
            frame_set_count,
            striped_direct = frame_set_count == 1,
            tlas_needs_serial,
            view_slots,
            sampler_slots,
            tlas_count,
            bindings_per_set,
            "initialized set0 descriptor manager"
        );

        Ok(mgr)
    }

    pub(super) fn get_heap_entry(&self, heap: DescHeapHandle) -> Option<Arc<DescHeapEntry>> {
        self.heaps.read().unwrap().get(&heap).cloned()
    }

    pub(super) fn with_set0_lock<R>(
        &self,
        stripes: StripeMask,
        has_tlas: bool,
        f: impl FnOnce(&mut Set0UpdateCtx<'_>) -> R,
    ) -> R {
        if self.set0_handles.len() == 1 {
            let mut ctx = Set0UpdateCtx {
                device: &self.device,
                target: Set0Target::Direct {
                    set: self.set0_handles[0],
                    direct_writes: &self.direct_writes,
                },
            };
            // Serialize non-UAB TLAS updates across set0 while keeping UAB updates striped per slot.
            with_striped_tlas_lock(
                self.tlas_needs_serial,
                &self.tlas_gate,
                &self.slot_stripes,
                stripes,
                has_tlas,
                || f(&mut ctx),
            )
        } else {
            let mut state = self.sets.lock().unwrap_or_else(|e| e.into_inner());
            let mut ctx = Set0UpdateCtx {
                device: &self.device,
                target: Set0Target::Buffered(&mut state),
            };
            f(&mut ctx)
        }
    }

    pub(super) fn update_set0_slot(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        mask: SlotMask,
        writes: &mut [vk::WriteDescriptorSet<'_>],
    ) {
        // Resolve heap Arc before taking set0 locks so self.heaps is never nested inside stripes/sets.
        let entry = self.get_heap_entry(heap);
        let mut stripes = StripeMask::default();
        stripes.insert_range(slot, 1);
        let mut has_tlas = mask.contains(SlotMask::TLAS);
        for w in writes.iter() {
            stripes.insert_range(w.dst_array_element, w.descriptor_count);
            if w.dst_binding == BIND_TLAS {
                has_tlas = true;
            }
        }
        self.with_set0_lock(stripes, has_tlas, |ctx| {
            ctx.apply(writes, &mut []);
            if let Some(ref entry) = entry {
                entry.slots.store(slot as usize, mask);
            }
        });
    }

    pub fn frame_set_count(&self) -> u32 {
        self.set0_handles.len() as u32
    }

    pub fn is_striped_direct(&self) -> bool {
        self.set0_handles.len() == 1
    }

    pub fn pin_current_set(&self) -> (u8, vk::DescriptorSet) {
        if self.set0_handles.len() == 1 {
            return (0, self.set0_handles[0]);
        }
        let mut state = self.sets.lock().unwrap_or_else(|e| e.into_inner());
        let idx = state.current;
        let entry = &mut state.entries[idx];
        entry.open_lists = entry.open_lists.saturating_add(1);
        (idx as u8, entry.set)
    }

    pub fn set_for_index(&self, idx: u8) -> vk::DescriptorSet {
        self.set0_handles
            .get(idx as usize)
            .copied()
            .unwrap_or(self.set0_handles[0])
    }

    pub fn release_pinned_set(&self, idx: u8, submitted: Option<(FenceHandle, u64)>) {
        if self.set0_handles.len() <= 1 {
            return;
        }
        let mut state = self.sets.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = state.entries.get_mut(idx as usize) else {
            return;
        };
        entry.open_lists = entry.open_lists.saturating_sub(1);
        if let Some((fence, val)) = submitted {
            if let Some(existing) = entry.pending.iter_mut().find(|(f, _)| *f == fence) {
                existing.1 = existing.1.max(val);
            } else {
                entry.pending.push((fence, val));
            }
        }
    }

    pub fn advance_frame(&self, device: &VkDevice) {
        if self.set0_handles.len() <= 1 || device.diag.is_device_lost() {
            return;
        }
        let mut counted_wait = false;
        loop {
            let wait_target = {
                let mut state = self.sets.lock().unwrap_or_else(|e| e.into_inner());
                let n = state.entries.len();
                let prev = state.current;
                let next = (prev + 1) % n;
                if state.entries[next].open_lists > 0 {
                    state.flip_skips += 1;
                    let open = state.entries[next].open_lists;
                    let skips = state.flip_skips;
                    drop(state);
                    self.warn_limited(format_args!(
                        "skipping set0 flip to slot {next}: open_lists={open} (skips={skips})"
                    ));
                    return;
                }
                let mut unready = None;
                state.entries[next].pending.retain(|&(fence, val)| {
                    let Some(cur) = device.fence_value_raw(fence) else {
                        return false;
                    };
                    if cur >= val {
                        false
                    } else {
                        if unready.is_none() {
                            unready = Some((fence, val));
                        }
                        true
                    }
                });
                if let Some(target) = unready {
                    if !counted_wait {
                        state.flip_waits += 1;
                        counted_wait = true;
                    }
                    Some(target)
                } else {
                    let src_set = state.entries[prev].set;
                    let dst_set = state.entries[next].set;
                    let FrameSets {
                        entries,
                        scratch_copies,
                        replayed,
                        current,
                        ..
                    } = &mut *state;
                    let next_entry = &mut entries[next];
                    let replayed_descs = collect_dirty_copies(
                        &mut next_entry.dirty,
                        &mut next_entry.dirty_mask,
                        src_set,
                        dst_set,
                        scratch_copies,
                    );
                    if !scratch_copies.is_empty() {
                        unsafe {
                            device.raw.update_descriptor_sets(&[], scratch_copies);
                        }
                        *replayed += replayed_descs;
                    }
                    *current = next;
                    None
                }
            };
            let Some((fence, val)) = wait_target else {
                return;
            };
            match device.fence_wait_cpu(fence, val, 10_000_000_000) {
                Ok(true) | Err(BackendError::InvalidHandle(_)) => continue,
                Ok(false) => {
                    let mut state = self.sets.lock().unwrap_or_else(|e| e.into_inner());
                    state.flip_skips += 1;
                    drop(state);
                    self.warn_limited(format_args!(
                        "timed out waiting for set0 fence {fence:?} value {val}; skipping flip"
                    ));
                    return;
                }
                Err(_) => return,
            }
        }
    }

    pub fn sync_pinned_set_before_submit(&self, device: &VkDevice, idx: u8) -> BackendResult<()> {
        if self.set0_handles.len() <= 1 || device.diag.is_device_lost() {
            return Ok(());
        }
        let target = idx as usize;
        loop {
            let wait_target = {
                let mut state = self.sets.lock().unwrap_or_else(|e| e.into_inner());
                let cur = state.current;
                if target == cur || target >= state.entries.len() || state.entries[target].dirty.is_empty() {
                    return Ok(());
                }
                let mut unready = None;
                state.entries[target].pending.retain(|&(fence, val)| {
                    let Some(done) = device.fence_value_raw(fence) else {
                        return false;
                    };
                    if done >= val {
                        false
                    } else {
                        if unready.is_none() {
                            unready = Some((fence, val));
                        }
                        true
                    }
                });
                if let Some(w) = unready {
                    Some(w)
                } else {
                    let src_set = state.entries[cur].set;
                    let dst_set = state.entries[target].set;
                    let FrameSets {
                        entries,
                        scratch_copies,
                        replayed,
                        ..
                    } = &mut *state;
                    let target_entry = &mut entries[target];
                    let replayed_descs = collect_dirty_copies(
                        &mut target_entry.dirty,
                        &mut target_entry.dirty_mask,
                        src_set,
                        dst_set,
                        scratch_copies,
                    );
                    if !scratch_copies.is_empty() {
                        unsafe {
                            device.raw.update_descriptor_sets(&[], scratch_copies);
                        }
                        *replayed += replayed_descs;
                    }
                    None
                }
            };
            let Some((fence, val)) = wait_target else {
                return Ok(());
            };
            match device.fence_wait_cpu(fence, val, 10_000_000_000) {
                Ok(true) | Err(BackendError::InvalidHandle(_)) => continue,
                Ok(false) => {
                    return Err(BackendError::Other(format!(
                        "timed out syncing pinned set0 slot {target} for fence {fence:?} value {val}"
                    )));
                }
                Err(err) => return Err(err),
            }
        }
    }

    pub fn stats(&self) -> (u64, u64, u64, u64) {
        if self.set0_handles.len() == 1 {
            return (self.direct_writes.load(Ordering::Relaxed), 0, 0, 0);
        }
        let state = self.sets.lock().unwrap_or_else(|e| e.into_inner());
        (state.writes, state.replayed, state.flip_waits, state.flip_skips)
    }

    pub(super) fn warn_limited(&self, msg: impl std::fmt::Display) {
        if self
            .warn_budget
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .is_ok()
        {
            tracing::warn!(target: "larp_gpu_vk::descriptors", "{msg}");
        }
    }

    pub fn set0_layout(&self) -> vk::DescriptorSetLayout {
        self.set0_layout
    }

    pub fn set0(&self) -> vk::DescriptorSet {
        if self.set0_handles.len() == 1 {
            return self.set0_handles[0];
        }
        let state = self.sets.lock().unwrap_or_else(|e| e.into_inner());
        state.entries[state.current].set
    }

    pub fn set0_descriptor_set(&self) -> vk::DescriptorSet {
        self.set0()
    }
}

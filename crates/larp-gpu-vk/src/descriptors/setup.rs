use super::geometry::{RegionLimits, Set0Geometry, plan_region_count, set0_desc_sizes};
use super::layouts::{build_empty_set_layout, build_set0_layout};
use super::*;
use crate::device::DescBufferCaps;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

static SYNC_WAITS: AtomicU64 = AtomicU64::new(0);
static SYNC_REPLAY_CALLS: AtomicU64 = AtomicU64::new(0);
static SYNC_HAZARDS: AtomicU64 = AtomicU64::new(0);
static SYNC_HAZARD_LOGGED: AtomicBool = AtomicBool::new(false);
static IN_FLIGHT_SUBMITS: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
static SUMMARY_START: OnceLock<Instant> = OnceLock::new();
static SUMMARY_LAST_MS: AtomicU64 = AtomicU64::new(0);
const SUMMARY_PERIOD_MS: u64 = 5_000;

pub struct PinnedSubmitGuard(u32);

impl Drop for PinnedSubmitGuard {
    fn drop(&mut self) {
        let mut mask = self.0;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(c) = IN_FLIGHT_SUBMITS.get(idx) {
                c.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }
}

struct HazardCtx {
    gfx_pso: Option<u64>,
    compute_pso: Option<u64>,
    target: usize,
    cur: usize,
    inflight: u32,
    pending: usize,
    invalid: u32,
    open: u32,
}

fn report_sync_hazard(ctx: &HazardCtx) {
    SYNC_HAZARDS.fetch_add(1, Ordering::Relaxed);
    if !SYNC_HAZARD_LOGGED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            target: "larp_gpu_vk::lat",
            "set0 write-while-in-flight: gfx_pso={:?} compute_pso={:?} target_set={} current_set={} inflight={} pending={} invalid_fence_drops={} open_lists={}",
            ctx.gfx_pso,
            ctx.compute_pso,
            ctx.target,
            ctx.cur,
            ctx.inflight,
            ctx.pending,
            ctx.invalid,
            ctx.open,
        );
    }
}

fn log_pinned_sync(target: usize, waits: u32, replayed: u64, psos: (Option<u64>, Option<u64>)) {
    if waits > 0 || replayed > 0 {
        tracing::debug!(
            target: "larp_gpu_vk::lat",
            "set0 pinned sync: target_set={target} waits={waits} replayed={replayed} gfx_pso={:?} compute_pso={:?}",
            psos.0,
            psos.1,
        );
    }
}

// The set0 layout plus its storage: a UAB pool with one set per frame slot, or descriptor-buffer regions.
struct Set0Backing {
    layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    binds: Box<[Set0Bind]>,
    descbuf: Option<DescBufSet0>,
}

impl Set0Backing {
    // Takes ownership of `layout` and destroys it on error.
    fn create(
        device: &VkDevice,
        layout: vk::DescriptorSetLayout,
        counts: [u32; SET0_BINDING_COUNT],
        requested: u32,
    ) -> BackendResult<Self> {
        let built = match device.desc_buffer.as_ref() {
            Some(caps) => {
                create_descbuf_set0(device, caps, layout, counts, requested).map(|db| Self {
                    layout,
                    pool: vk::DescriptorPool::null(),
                    binds: region_binds(db.regions()),
                    descbuf: Some(db),
                })
            }
            None => {
                create_classic_sets(device, layout, counts, requested).map(|(pool, sets)| Self {
                    layout,
                    pool,
                    binds: sets.into_iter().map(Set0Bind::Set).collect(),
                    descbuf: None,
                })
            }
        };
        if built.is_err() {
            unsafe { device.raw.destroy_descriptor_set_layout(layout, None) };
        }
        built
    }

    // SAFETY: the GPU no longer reads set0.
    unsafe fn destroy(mut self, device: &VkDevice) {
        unsafe {
            if let Some(db) = self.descbuf.as_mut() {
                db.destroy(device);
            }
            device.raw.destroy_descriptor_pool(self.pool, None);
            device.raw.destroy_descriptor_set_layout(self.layout, None);
        }
    }
}

fn create_classic_sets(
    device: &VkDevice,
    layout: vk::DescriptorSetLayout,
    counts: [u32; SET0_BINDING_COUNT],
    requested: u32,
) -> BackendResult<(vk::DescriptorPool, Vec<vk::DescriptorSet>)> {
    let view_slots = counts[BIND_SAMPLED_IMAGE as usize];
    let sampler_slots = counts[BIND_SAMPLER_HEAP as usize];
    let tlas_count = counts[BIND_TLAS as usize];
    let bindings_per_set = total_bindings_per_set(view_slots, sampler_slots, tlas_count);
    let max_uab = device.max_update_after_bind_descriptors();
    let frame_set_count = clamp_frame_set_count(requested, bindings_per_set, max_uab);
    if frame_set_count < requested {
        tracing::warn!(
            target: "larp_gpu_vk::descriptors",
            requested,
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
    let pool = unsafe {
        device
            .raw
            .create_descriptor_pool(&pool_info, None)
            .map_err(|e| vk_err("create set0 descriptor pool", e))?
    };
    let layouts = vec![layout; frame_set_count as usize];
    let alloc_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    let sets = unsafe {
        device
            .raw
            .allocate_descriptor_sets(&alloc_info)
            .map_err(|e| {
                device.raw.destroy_descriptor_pool(pool, None);
                vk_err("allocate set0 descriptor sets", e)
            })?
    };
    Ok((pool, sets))
}

fn create_descbuf_set0(
    device: &VkDevice,
    caps: &DescBufferCaps,
    layout: vk::DescriptorSetLayout,
    counts: [u32; SET0_BINDING_COUNT],
    requested: u32,
) -> BackendResult<DescBufSet0> {
    // Binding offsets are driver-defined (U5): query every one instead of assuming packing.
    let layout_size = unsafe { caps.ext.get_descriptor_set_layout_size(layout) };
    let mut offsets = [0u64; SET0_BINDING_COUNT];
    for (binding, offset) in offsets.iter_mut().enumerate() {
        *offset = unsafe {
            caps.ext
                .get_descriptor_set_layout_binding_offset(layout, binding as u32)
        };
    }
    let geom = Set0Geometry::new(
        offsets,
        set0_desc_sizes(&caps.sizes, device.has_ray_query),
        counts,
        layout_size,
        caps.offset_alignment,
    );
    let regions = plan_region_count(&geom, requested, &RegionLimits::of(caps)).map_err(|e| {
        BackendError::Unsupported(format!(
            "LARP_VK_DESC_BUFFER=1: {e}; unset LARP_VK_DESC_BUFFER to use classic descriptor sets"
        ))
    })?;
    if regions < requested {
        tracing::warn!(
            target: "larp_gpu_vk::descriptors",
            requested,
            clamped = regions,
            stride = geom.stride,
            "clamping set0 descriptor-buffer regions to fit the descriptor buffer address space and ranges"
        );
    }
    DescBufSet0::new(device, geom, regions)
}

impl DescriptorManager {
    pub fn new(device: Arc<VkDevice>, resources: Arc<ResourceStore>) -> BackendResult<Self> {
        let view_slots = if device.caps.view_heap_limit > 0 {
            device.caps.view_heap_limit
        } else {
            MAX_VIEW_SLOTS_PORTABLE
        };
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
        let descbuf_mode = device.uses_descriptor_buffer();
        // Descriptor buffers have no update-after-bind, so TLAS writes never need the serial gate.
        let tlas_needs_serial =
            !descbuf_mode && device.has_ray_query && !device.has_accel_update_after_bind;
        let set0_layout = build_set0_layout(
            &device,
            descbuf_mode,
            view_slots,
            sampler_slots,
            tlas_count,
            tlas_type,
            tlas_needs_serial,
        )?;

        let bindings_per_set = total_bindings_per_set(view_slots, sampler_slots, tlas_count);
        let lat_env = std::env::var("LARP_FRAME_LATENCY").ok();
        let sync_env = std::env::var("LARP_SYNC_MODE").ok();
        let requested_sets = requested_frame_set_count(lat_env.as_deref(), sync_env.as_deref());
        let counts = set0_binding_counts(view_slots, sampler_slots, tlas_count);
        let backing = Set0Backing::create(&device, set0_layout, counts, requested_sets)?;

        let empty_set_layout = match build_empty_set_layout(&device, descbuf_mode) {
            Ok(layout) => layout,
            Err(err) => {
                unsafe { backing.destroy(&device) };
                return Err(err);
            }
        };

        let null_res = match create_null_resources(&resources) {
            Ok(res) => res,
            Err(err) => {
                unsafe {
                    device
                        .raw
                        .destroy_descriptor_set_layout(empty_set_layout, None);
                    backing.destroy(&device);
                }
                return Err(err);
            }
        };

        let frame_set_count = backing.binds.len() as u32;
        let mask_len = if frame_set_count > 1 {
            view_slots.max(sampler_slots) as usize
        } else {
            0
        };
        let entries: Vec<FrameSet> = (0..frame_set_count)
            .map(|_| FrameSet {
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
            set0_layout: backing.layout,
            set0_pool: backing.pool,
            set0_binds: backing.binds,
            descbuf: backing.descbuf,
            sets: Mutex::new(FrameSets {
                current: 0,
                entries,
                scratch_runs: Vec::new(),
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
        mgr.init_set0(fallback_sampler);

        tracing::info!(
            target: "larp_gpu_vk::descriptors",
            frame_set_count,
            striped_direct = frame_set_count == 1,
            descriptor_buffer = descbuf_mode,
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
        let descbuf = self.descbuf.as_ref();
        if self.set0_binds.len() == 1 {
            let mut ctx = Set0UpdateCtx {
                device: &self.device,
                descbuf,
                binds: &self.set0_binds,
                target: Set0Target::Direct(&self.direct_writes),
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
                descbuf,
                binds: &self.set0_binds,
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
        writes: &[Set0Write],
    ) {
        // Resolve heap Arc before taking set0 locks so self.heaps is never nested inside stripes/sets.
        let entry = self.get_heap_entry(heap);
        let mut stripes = StripeMask::default();
        stripes.insert_range(slot, 1);
        let mut has_tlas = mask.contains(SlotMask::TLAS);
        for w in writes {
            stripes.insert_range(w.elem, 1);
            if w.binding == BIND_TLAS {
                has_tlas = true;
            }
        }
        self.with_set0_lock(stripes, has_tlas, |ctx| {
            ctx.apply(writes, &[]);
            if let Some(ref entry) = entry {
                entry.slots.store(slot as usize, mask);
            }
        });
    }

    pub fn frame_set_count(&self) -> u32 {
        self.set0_binds.len() as u32
    }

    pub fn is_striped_direct(&self) -> bool {
        self.set0_binds.len() == 1
    }

    pub fn pin_current_set(&self) -> (u8, Set0Bind) {
        if self.set0_binds.len() == 1 {
            return (0, self.set0_binds[0]);
        }
        let mut state = self.sets.lock().unwrap_or_else(|e| e.into_inner());
        let idx = state.current;
        let entry = &mut state.entries[idx];
        entry.open_lists = entry.open_lists.saturating_add(1);
        (idx as u8, self.set0_binds[idx])
    }

    pub fn set_for_index(&self, idx: u8) -> Set0Bind {
        self.set0_binds
            .get(idx as usize)
            .copied()
            .unwrap_or(self.set0_binds[0])
    }

    // Replays `dst`'s dirty runs from the latest set0 contents: set `src` (classic) or the host shadow (descbuf).
    fn replay_dirty(
        &self,
        device: &VkDevice,
        state: &mut FrameSets,
        src: usize,
        dst: usize,
    ) -> u64 {
        let FrameSets {
            entries,
            scratch_runs,
            scratch_copies,
            ..
        } = state;
        let entry = &mut entries[dst];
        let total = collect_dirty_runs(&mut entry.dirty, &mut entry.dirty_mask, scratch_runs);
        if scratch_runs.is_empty() {
            return 0;
        }
        match (
            self.descbuf.as_ref(),
            self.set0_binds[src],
            self.set0_binds[dst],
        ) {
            (Some(db), _, Set0Bind::Region(region)) => {
                for &(binding, start, len) in scratch_runs.iter() {
                    db.replay_run(u32::from(region), binding, start, len);
                }
            }
            (None, Set0Bind::Set(src_set), Set0Bind::Set(dst_set)) => {
                scratch_copies.clear();
                scratch_copies.extend(
                    scratch_runs
                        .iter()
                        .map(|&run| run_copy(src_set, dst_set, run)),
                );
                unsafe {
                    device.raw.update_descriptor_sets(&[], scratch_copies);
                }
            }
            (_, src, dst) => {
                unreachable!("set0 replay {src:?} -> {dst:?} does not match the descriptor mode")
            }
        }
        total
    }

    pub fn release_pinned_set(&self, idx: u8, submitted: Option<(FenceHandle, u64)>) {
        if self.set0_binds.len() <= 1 {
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
        if self.set0_binds.len() <= 1 || device.diag.is_device_lost() {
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
                let mut invalid_drops = 0u32;
                state.entries[next].pending.retain(|&(fence, val)| {
                    let Some(cur) = device.fence_value_raw(fence) else {
                        invalid_drops += 1;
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
                if invalid_drops != 0 {
                    report_sync_hazard(&HazardCtx {
                        gfx_pso: None,
                        compute_pso: None,
                        target: next,
                        cur: prev,
                        inflight: IN_FLIGHT_SUBMITS
                            .get(next)
                            .map_or(0, |c| c.load(Ordering::Acquire)),
                        pending: state.entries[next].pending.len(),
                        invalid: invalid_drops,
                        open: state.entries[next].open_lists,
                    });
                }
                if let Some(target) = unready {
                    if !counted_wait {
                        state.flip_waits += 1;
                        counted_wait = true;
                    }
                    Some(target)
                } else {
                    let replayed_descs = self.replay_dirty(device, &mut state, prev, next);
                    state.replayed += replayed_descs;
                    state.current = next;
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

    pub fn current_set0_index(&self) -> u8 {
        if self.set0_binds.len() <= 1 {
            return 0;
        }
        self.sets.lock().unwrap_or_else(|e| e.into_inner()).current as u8
    }

    pub fn pinned_sync_stats(&self) -> (u64, u64, u64) {
        (
            SYNC_WAITS.load(Ordering::Relaxed),
            SYNC_REPLAY_CALLS.load(Ordering::Relaxed),
            SYNC_HAZARDS.load(Ordering::Relaxed),
        )
    }

    pub fn begin_pinned_submit(&self, mask: u32) -> PinnedSubmitGuard {
        let mut bits = mask;
        while bits != 0 {
            let idx = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if let Some(c) = IN_FLIGHT_SUBMITS.get(idx) {
                c.fetch_add(1, Ordering::AcqRel);
            }
        }
        PinnedSubmitGuard(mask)
    }

    fn log_sync_summary_throttled(&self) {
        let now_ms = SUMMARY_START.get_or_init(Instant::now).elapsed().as_millis() as u64;
        let last = SUMMARY_LAST_MS.load(Ordering::Relaxed);
        if now_ms.saturating_sub(last) < SUMMARY_PERIOD_MS
            || SUMMARY_LAST_MS
                .compare_exchange(last, now_ms, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        let (waits, replay_calls, hazards) = self.pinned_sync_stats();
        let (_, replayed_descs, flip_waits, flip_skips) = self.stats();
        tracing::info!(
            target: "larp_gpu_vk::lat",
            "set0 sync summary: sync_waits={waits} sync_replay_calls={replay_calls} replayed_descs={replayed_descs} flip_waits={flip_waits} flip_skips={flip_skips} hazards={hazards}"
        );
    }

    pub fn sync_pinned_set_before_submit(
        &self,
        device: &VkDevice,
        idx: u8,
        psos: (Option<u64>, Option<u64>),
    ) -> BackendResult<(u32, u64)> {
        if self.set0_binds.len() <= 1 || device.diag.is_device_lost() {
            return Ok((0, 0));
        }
        self.log_sync_summary_throttled();
        let target = idx as usize;
        let mut waits = 0u32;
        let mut replayed_total = 0u64;
        loop {
            let wait_target = {
                let mut state = self.sets.lock().unwrap_or_else(|e| e.into_inner());
                let cur = state.current;
                if target == cur || target >= state.entries.len() || state.entries[target].dirty.is_empty() {
                    drop(state);
                    log_pinned_sync(target, waits, replayed_total, psos);
                    return Ok((waits, replayed_total));
                }
                let mut unready = None;
                let mut invalid_drops = 0u32;
                state.entries[target].pending.retain(|&(fence, val)| {
                    let Some(done) = device.fence_value_raw(fence) else {
                        invalid_drops += 1;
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
                    let pending_left = state.entries[target].pending.len();
                    let open_lists = state.entries[target].open_lists;
                    let inflight = IN_FLIGHT_SUBMITS
                        .get(target)
                        .map_or(0, |c| c.load(Ordering::Acquire));
                    if inflight != 0 || pending_left != 0 || invalid_drops != 0 {
                        report_sync_hazard(&HazardCtx {
                            gfx_pso: psos.0,
                            compute_pso: psos.1,
                            target,
                            cur,
                            inflight,
                            pending: pending_left,
                            invalid: invalid_drops,
                            open: open_lists,
                        });
                    }
                    let replayed_descs = self.replay_dirty(device, &mut state, cur, target);
                    if replayed_descs > 0 {
                        state.replayed += replayed_descs;
                        replayed_total += replayed_descs;
                        SYNC_REPLAY_CALLS.fetch_add(1, Ordering::Relaxed);
                    }
                    None
                }
            };
            let Some((fence, val)) = wait_target else {
                log_pinned_sync(target, waits, replayed_total, psos);
                return Ok((waits, replayed_total));
            };
            waits += 1;
            SYNC_WAITS.fetch_add(1, Ordering::Relaxed);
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
        if self.set0_binds.len() == 1 {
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
}

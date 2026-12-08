use super::geometry::{RegionLimits, Set0Geometry, plan_region_count, set0_desc_sizes};
use super::layouts::{build_empty_set_layout, build_set0_layout};
use super::descbuf::EncodedBatch;
use super::raw::WRITE_CHUNK;
use super::ring::{DirtyRun, FlipCommit, FlipPrep, SyncOutcome, SyncPrep};
use super::*;
use crate::device::DescBufferCaps;
use std::ops::Range;
use std::sync::{OnceLock, PoisonError};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

static SYNC_HAZARD_LOGGED: AtomicBool = AtomicBool::new(false);
static IN_FLIGHT_SUBMITS: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
static SUMMARY_START: OnceLock<Instant> = OnceLock::new();
static SUMMARY_LAST_MS: AtomicU64 = AtomicU64::new(0);
const SUMMARY_PERIOD_MS: u64 = 5_000;
const SET0_FENCE_TIMEOUT_NS: u64 = 10_000_000_000;
const REPLAY_COPY_CHUNK: usize = 32;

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

fn log_sync_hazard_once(ctx: &HazardCtx) {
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

fn in_flight_submits(target: usize) -> u32 {
    IN_FLIGHT_SUBMITS
        .get(target)
        .map_or(0, |c| c.load(Ordering::Acquire))
}

fn ring_hazard_ctx(
    ring: &FrameRing,
    target: usize,
    invalid: u32,
    psos: (Option<u64>, Option<u64>),
) -> HazardCtx {
    HazardCtx {
        gfx_pso: psos.0,
        compute_pso: psos.1,
        target,
        cur: ring.current(),
        inflight: in_flight_submits(target),
        pending: ring.pending_len(target),
        invalid,
        open: ring.open_lists(target),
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

// Classic set0 storage, or the single GPU-ordered descriptor buffer with its dirty-chunk uploader.
enum Set0Storage {
    Classic(vk::DescriptorPool, Vec<vk::DescriptorSet>),
    DescBuf(DescBufSet0, Set0Uploader),
}

// The set0 layout plus its storage: a UAB pool with one set per frame slot, or one descriptor-buffer region.
struct Set0Backing {
    layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    binds: Box<[Set0Bind]>,
    descbuf: Option<DescBufSet0>,
    uploader: Option<Set0Uploader>,
    mode: Set0Mode,
    host_frames: u32,
}

impl Set0Backing {
    // Takes ownership of `layout` and destroys it on error.
    fn create(
        device: &VkDevice,
        layout: vk::DescriptorSetLayout,
        counts: [u32; SET0_BINDING_COUNT],
        logical_frames: u32,
    ) -> BackendResult<Self> {
        let mode = Set0Mode::select(device.desc_buffer.is_some());
        let requested = mode.physical_request(logical_frames);
        let storage = match device.desc_buffer.as_ref() {
            Some(caps) => create_descbuf_set0(device, caps, layout, counts),
            None => create_classic_sets(device, layout, counts, requested)
                .map(|(pool, sets)| Set0Storage::Classic(pool, sets)),
        };
        let (pool, binds, descbuf, uploader): (_, Box<[Set0Bind]>, _, _) = match storage {
            Ok(Set0Storage::Classic(pool, sets)) => (
                pool,
                sets.into_iter().map(Set0Bind::Set).collect(),
                None,
                None,
            ),
            Ok(Set0Storage::DescBuf(db, uploader)) => (
                vk::DescriptorPool::null(),
                vec![Set0Bind::Region(0)].into_boxed_slice(),
                Some(db),
                Some(uploader),
            ),
            Err(err) => {
                unsafe { device.raw.destroy_descriptor_set_layout(layout, None) };
                return Err(err);
            }
        };
        Ok(Self {
            layout,
            pool,
            host_frames: mode.host_frames(logical_frames, binds.len() as u32),
            binds,
            descbuf,
            uploader,
            mode,
        })
    }

    // SAFETY: the GPU no longer reads set0.
    unsafe fn destroy(mut self, device: &VkDevice) {
        unsafe {
            if let Some(uploader) = self.uploader.as_mut() {
                uploader.destroy(device);
            }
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
) -> BackendResult<Set0Storage> {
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
    plan_region_count(&geom, 1, &RegionLimits::of(caps)).map_err(|e| {
        BackendError::Unsupported(format!(
            "LARP_VK_DESC_BUFFER=1: {e}; unset LARP_VK_DESC_BUFFER to use classic descriptor sets"
        ))
    })?;
    let mut db = DescBufSet0::new(device, geom)?;
    match Set0Uploader::new(device) {
        Ok(uploader) => Ok(Set0Storage::DescBuf(db, uploader)),
        Err(err) => {
            unsafe { db.destroy(device) };
            Err(err)
        }
    }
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
        let ring_env = std::env::var("LARP_VK_DESC_BUFFER_RING").ok();
        if crate::device::parse_desc_buffer_env(ring_env.as_deref()) {
            tracing::info!(
                target: "larp_gpu_vk::descriptors",
                "LARP_VK_DESC_BUFFER_RING is obsolete; set0 descriptor buffer uses GPU-ordered dirty-chunk upload"
            );
        }
        let logical_frames = requested_frame_set_count(lat_env.as_deref(), sync_env.as_deref());
        let counts = set0_binding_counts(view_slots, sampler_slots, tlas_count);
        let backing = Set0Backing::create(&device, set0_layout, counts, logical_frames)?;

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
        let host_frames = backing.host_frames;
        let set0_mode = backing.mode;
        let dirty_counts = if frame_set_count > 1 {
            counts
        } else {
            [0; SET0_BINDING_COUNT]
        };

        let mgr = Self {
            device,
            resources,
            null_res,
            set0_layout: backing.layout,
            set0_pool: backing.pool,
            set0_binds: backing.binds,
            descbuf: backing.descbuf,
            set0_uploader: backing.uploader,
            host_frames,
            sync_waits: AtomicU64::new(0),
            sync_replay_calls: AtomicU64::new(0),
            sync_hazards: AtomicU64::new(0),
            ring: RwLock::new(FrameRing::new(frame_set_count as usize, dirty_counts)),
            slot_stripes: make_slot_stripes(),
            tlas_needs_serial,
            tlas_gate: RwLock::new(()),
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
            host_frames,
            set0_mode = ?set0_mode,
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

    fn read_ring(&self) -> std::sync::RwLockReadGuard<'_, FrameRing> {
        self.ring.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write_ring(&self) -> std::sync::RwLockWriteGuard<'_, FrameRing> {
        self.ring.write().unwrap_or_else(PoisonError::into_inner)
    }

    // Lock order: heaps -> ring -> tlas_gate -> slot_stripes (ascending, all of them for set0 upload) -> ring entry pending.
    pub(super) fn with_set0_lock<R>(
        &self,
        stripes: StripeMask,
        has_tlas: bool,
        f: impl FnOnce(&Set0UpdateCtx<'_>) -> R,
    ) -> R {
        let counters = &self.slot_stripes[stripes.lowest().unwrap_or(0)];
        let descbuf = self.descbuf.as_ref();
        let locked = |ctx: &Set0UpdateCtx<'_>| {
            with_striped_tlas_lock(
                self.tlas_needs_serial,
                &self.tlas_gate,
                &self.slot_stripes,
                stripes,
                has_tlas,
                || f(ctx),
            )
        };
        if self.is_striped_direct() {
            return locked(&Set0UpdateCtx {
                device: &self.device,
                descbuf,
                bind: self.set0_binds[0],
                sink: Set0Sink {
                    ring: None,
                    counters,
                },
            });
        }
        let ring = self.read_ring();
        let cur = ring.current();
        locked(&Set0UpdateCtx {
            device: &self.device,
            descbuf,
            bind: self.set0_binds[cur],
            sink: Set0Sink {
                ring: Some((&*ring, cur)),
                counters,
            },
        })
    }

    pub(super) fn update_set0_slot(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        mask: SlotMask,
        writes: &[Set0Write],
    ) {
        // Resolve heap Arc before taking set0 locks so self.heaps is never nested inside ring/stripes.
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
        let mut batch = EncodedBatch::new();
        let spilled: Vec<EncodedWrite>;
        let prepared = match self.descbuf.as_ref() {
            None => Set0Writes::Classic(writes),
            Some(db) if writes.len() <= WRITE_CHUNK => {
                for w in writes {
                    batch.push(db.prepare(&self.device, w));
                }
                Set0Writes::Encoded(batch.as_slice())
            }
            Some(db) => {
                spilled = writes.iter().map(|w| db.prepare(&self.device, w)).collect();
                Set0Writes::Encoded(&spilled)
            }
        };
        self.with_set0_lock(stripes, has_tlas, |ctx| {
            ctx.write(prepared);
            if let Some(ref entry) = entry {
                entry.slots.store(slot as usize, mask);
            }
        });
    }

    pub fn frame_set_count(&self) -> u32 {
        self.set0_binds.len() as u32
    }

    pub fn host_frame_count(&self) -> u32 {
        self.host_frames
    }

    pub fn is_striped_direct(&self) -> bool {
        self.set0_binds.len() == 1
    }

    pub fn pin_current_set(&self) -> (u8, Set0Bind) {
        if self.is_striped_direct() {
            return (0, self.set0_binds[0]);
        }
        let idx = self.read_ring().pin();
        (idx as u8, self.set0_binds[idx])
    }

    pub fn set_for_index(&self, idx: u8) -> Set0Bind {
        self.set0_binds
            .get(idx as usize)
            .copied()
            .unwrap_or(self.set0_binds[0])
    }

    // Runs under ring write: copies `to`'s dirty runs from classic set `from`; descriptor buffers never flip.
    fn replay_dirty(
        &self,
        from: usize,
        to: usize,
        runs: &[DirtyRun],
        _scratch: &mut Vec<Range<usize>>,
    ) -> (u64, u64) {
        match (self.set0_binds[from], self.set0_binds[to]) {
            (Set0Bind::Set(src_set), Set0Bind::Set(dst_set)) => {
                let mut copies = [vk::CopyDescriptorSet::default(); REPLAY_COPY_CHUNK];
                let mut bursts = 0u64;
                for chunk in runs.chunks(REPLAY_COPY_CHUNK) {
                    for (slot, &run) in copies.iter_mut().zip(chunk) {
                        *slot = run_copy(src_set, dst_set, run);
                    }
                    unsafe {
                        self.device
                            .raw
                            .update_descriptor_sets(&[], &copies[..chunk.len()]);
                    }
                    bursts += 1;
                }
                (0, bursts)
            }
            (src, dst) => {
                unreachable!("set0 replay {src:?} -> {dst:?} needs classic descriptor sets")
            }
        }
    }

    pub fn release_pinned_set(&self, idx: u8, submitted: Option<(FenceHandle, u64)>) {
        if self.is_striped_direct() {
            return;
        }
        self.read_ring().release(idx as usize, submitted);
    }

    pub fn advance_frame(&self, device: &VkDevice) {
        self.log_sync_summary_throttled();
        if self.is_striped_direct() || device.diag.is_device_lost() {
            return;
        }
        let mut counted_wait = false;
        loop {
            let ring = self.read_ring();
            let prep = ring.prepare_flip(!counted_wait, |f| device.fence_value_raw(f));
            match prep {
                FlipPrep::Skip { next, open } => {
                    let skips = ring.flip_skips();
                    drop(ring);
                    self.warn_limited(format_args!(
                        "skipping set0 flip to slot {next}: open_lists={open} (skips={skips})"
                    ));
                    return;
                }
                FlipPrep::Wait {
                    next,
                    fence,
                    val,
                    dropped,
                    ..
                } => {
                    if dropped != 0 {
                        self.report_ring_hazard(&ring, next, dropped, (None, None));
                    }
                    drop(ring);
                    counted_wait = true;
                    match device.fence_wait_cpu(fence, val, SET0_FENCE_TIMEOUT_NS) {
                        Ok(true) | Err(BackendError::InvalidHandle(_)) => continue,
                        Ok(false) => {
                            self.read_ring().note_flip_skip();
                            self.warn_limited(format_args!(
                                "timed out waiting for set0 fence {fence:?} value {val}; skipping flip"
                            ));
                            return;
                        }
                        Err(_) => return,
                    }
                }
                FlipPrep::Ready {
                    prev,
                    next,
                    dropped,
                } => {
                    if dropped != 0 {
                        self.report_ring_hazard(&ring, next, dropped, (None, None));
                    }
                    drop(ring);
                    let commit = self.write_ring().commit_flip(prev, |from, to, runs, scratch| {
                        self.replay_dirty(from, to, runs, scratch)
                    });
                    match commit {
                        FlipCommit::Retry => continue,
                        FlipCommit::Stale | FlipCommit::Flipped { .. } => return,
                    }
                }
            }
        }
    }

    pub fn current_set0_index(&self) -> u8 {
        if self.is_striped_direct() {
            return 0;
        }
        self.read_ring().current() as u8
    }

    fn report_ring_hazard(
        &self,
        ring: &FrameRing,
        target: usize,
        invalid: u32,
        psos: (Option<u64>, Option<u64>),
    ) {
        self.sync_hazards.fetch_add(1, Ordering::Relaxed);
        log_sync_hazard_once(&ring_hazard_ctx(ring, target, invalid, psos));
    }

    pub fn pinned_sync_stats(&self) -> (u64, u64, u64) {
        (
            self.sync_waits.load(Ordering::Relaxed),
            self.sync_replay_calls.load(Ordering::Relaxed),
            self.sync_hazards.load(Ordering::Relaxed),
        )
    }

    pub fn begin_pinned_submit(&self, mask: u32) -> PinnedSubmitGuard {
        if self.is_striped_direct() {
            return PinnedSubmitGuard(0);
        }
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

    // Must run with no ring guard held: telemetry() takes ring read.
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
        let t = self.telemetry();
        let u = self.set0_upload_stats();
        tracing::info!(
            target: "larp_gpu_vk::lat",
            "set0 sync summary: sync_waits={waits} sync_replay_calls={replay_calls} requested={} written={} elided={} replayed_descs={} replayed_bytes={} replay_bursts={} flip_waits={} flip_skips={} sampler_hits={} sampler_misses={} image_view_hits={} image_view_misses={} hazards={hazards} uploads={} upload_bytes={} upload_regions={} upload_blocks={} upload_grows={} stripe_hold_ns_max={}",
            t.requested,
            t.written,
            t.elided,
            t.replayed,
            t.replayed_bytes,
            t.replay_bursts,
            t.flip_waits,
            t.flip_skips,
            t.sampler_hits,
            t.sampler_misses,
            t.image_view_hits,
            t.image_view_misses,
            u.uploads,
            u.bytes,
            u.regions,
            u.blocks,
            u.grows,
            u.stripe_hold_ns_max,
        );
    }

    pub fn sync_pinned_set_before_submit(
        &self,
        device: &VkDevice,
        idx: u8,
        psos: (Option<u64>, Option<u64>),
    ) -> BackendResult<(u32, u64)> {
        if self.is_striped_direct() || device.diag.is_device_lost() {
            return Ok((0, 0));
        }
        self.log_sync_summary_throttled();
        let target = idx as usize;
        let mut waits = 0u32;
        let mut replayed_total = 0u64;
        loop {
            let ring = self.read_ring();
            match ring.prepare_sync(target, |f| device.fence_value_raw(f)) {
                SyncPrep::NoOp => break,
                SyncPrep::Wait { fence, val, .. } => {
                    drop(ring);
                    waits += 1;
                    self.sync_waits.fetch_add(1, Ordering::Relaxed);
                    match device.fence_wait_cpu(fence, val, SET0_FENCE_TIMEOUT_NS) {
                        Ok(true) | Err(BackendError::InvalidHandle(_)) => continue,
                        Ok(false) => {
                            return Err(BackendError::Other(format!(
                                "timed out syncing pinned set0 slot {target} for fence {fence:?} value {val}"
                            )));
                        }
                        Err(err) => return Err(err),
                    }
                }
                SyncPrep::Ready { dropped } => {
                    if in_flight_submits(target) != 0
                        || ring.pending_len(target) != 0
                        || dropped != 0
                    {
                        self.report_ring_hazard(&ring, target, dropped, psos);
                    }
                    drop(ring);
                    let outcome = self.write_ring().commit_sync(target, |from, to, runs, scratch| {
                        self.replay_dirty(from, to, runs, scratch)
                    });
                    match outcome {
                        SyncOutcome::Retry => continue,
                        SyncOutcome::Clean => break,
                        SyncOutcome::Replayed(commit) => {
                            replayed_total += commit.replayed;
                            self.sync_replay_calls.fetch_add(1, Ordering::Relaxed);
                            break;
                        }
                    }
                }
            }
        }
        log_pinned_sync(target, waits, replayed_total, psos);
        Ok((waits, replayed_total))
    }

    pub(super) fn telemetry(&self) -> Set0Telemetry {
        let cache = self
            .descbuf
            .as_ref()
            .map_or((0, 0, 0, 0), DescBufSet0::cache_stats);
        Set0Telemetry::gather(&self.slot_stripes[..], &self.read_ring(), cache)
    }

    pub fn stats(&self) -> (u64, u64, u64, u64) {
        self.telemetry().frame_stats()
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

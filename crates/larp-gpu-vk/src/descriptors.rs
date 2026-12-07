use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use ash::vk;
use ash::vk::Handle as _;
use larp_gpu_abi::{
    BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE,
    BIND_STORAGE_TEXEL, BIND_TLAS, BIND_UNIFORM_TEXEL, BackendError, BackendResult, BufferId,
    BufferSrvDesc, BufferUavDesc, CbvDesc, ComponentMapping, DescHeapHandle, DescHeapInfo,
    DescHeapKind, DxgiFormat, FenceHandle, ImageId, ImageSrvDesc, ImageUavDesc, MAX_SAMPLER_SLOTS,
    MAX_VIEW_SLOTS_PORTABLE, MemoryKind, MemoryPool, PUSH_CONSTANTS_SIZE, ResourceDesc,
    SampleDesc, SamplerDesc, StaticSamplerDesc,
};

use super::device::VkDevice;
use super::resource::{ResourceStore, dxgi_to_vk_format, is_depth_dxgi, vk_format_aspect};

#[derive(Clone, Copy, Debug)]
pub struct StaticSamplerSet {
    pub layout: vk::DescriptorSetLayout,
    pub set: vk::DescriptorSet,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct SamplerKey {
    filter: u32,
    address_u: u32,
    address_v: u32,
    address_w: u32,
    mip_lod_bias: u32,
    max_anisotropy: u32,
    comparison_func: u32,
    border_color: [u32; 4],
    min_lod: u32,
    max_lod: u32,
}

impl SamplerKey {
    fn from_desc(desc: &SamplerDesc) -> Self {
        let canon = |f: f32| if f == 0.0 { 0u32 } else { f.to_bits() };
        Self {
            filter: desc.filter,
            address_u: desc.address_u,
            address_v: desc.address_v,
            address_w: desc.address_w,
            mip_lod_bias: canon(desc.mip_lod_bias),
            max_anisotropy: desc.max_anisotropy,
            comparison_func: desc.comparison_func,
            border_color: [
                canon(desc.border_color[0]),
                canon(desc.border_color[1]),
                canon(desc.border_color[2]),
                canon(desc.border_color[3]),
            ],
            min_lod: canon(desc.min_lod),
            max_lod: canon(desc.max_lod),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct SlotMask(u8);

impl SlotMask {
    const EMPTY: Self = Self(0);
    const SAMPLED_IMAGE: Self = Self(1 << 0);
    const STORAGE_IMAGE: Self = Self(1 << 1);
    const STORAGE_BUFFER: Self = Self(1 << 2);
    const UNIFORM_TEXEL: Self = Self(1 << 3);
    const STORAGE_TEXEL: Self = Self(1 << 4);
    const TLAS: Self = Self(1 << 5);
    const SAMPLER: Self = Self(1 << 6);

    const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl std::ops::BitOr for SlotMask {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for SlotMask {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

struct SlotMasks(Box<[AtomicU8]>);

impl SlotMasks {
    fn new(len: usize) -> Self {
        let slots: Vec<AtomicU8> = (0..len)
            .map(|_| AtomicU8::new(SlotMask::EMPTY.0))
            .collect();
        Self(slots.into_boxed_slice())
    }

    #[inline]
    fn load(&self, index: usize) -> SlotMask {
        self.0
            .get(index)
            .map_or(SlotMask::EMPTY, |cell| SlotMask(cell.load(Ordering::Acquire)))
    }

    #[inline]
    fn store(&self, index: usize, mask: SlotMask) {
        if let Some(cell) = self.0.get(index) {
            cell.store(mask.0, Ordering::Release);
        }
    }
}

struct DescHeapEntry {
    kind: DescHeapKind,
    count: u32,
    slots: SlotMasks,
}

const NULL_BUFFER_SIZE: u64 = 256;
const SET0_BINDING_COUNT: usize = 7;
const SLOT_STRIPE_COUNT: usize = 128;
const SLOT_STRIPE_MASK: usize = SLOT_STRIPE_COUNT - 1;

#[repr(align(64))]
struct StripeLock(Mutex<()>);

fn make_slot_stripes() -> Box<[StripeLock; SLOT_STRIPE_COUNT]> {
    let stripes: Vec<StripeLock> = (0..SLOT_STRIPE_COUNT)
        .map(|_| StripeLock(Mutex::new(())))
        .collect();
    stripes
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct StripeMask(u128);

impl StripeMask {
    #[inline]
    fn insert_range(&mut self, start: u32, count: u32) {
        if count == 0 {
            return;
        }
        if count as usize >= SLOT_STRIPE_COUNT {
            self.0 = u128::MAX;
            return;
        }
        let bits = (1u128 << count) - 1;
        self.0 |= bits.rotate_left((start as usize & SLOT_STRIPE_MASK) as u32);
    }

    #[inline]
    fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    fn single_stripe(self) -> Option<usize> {
        self.0
            .is_power_of_two()
            .then(|| self.0.trailing_zeros() as usize)
    }

    #[inline]
    fn for_each_ascending(self, mut f: impl FnMut(usize)) {
        let mut rem = self.0;
        while rem != 0 {
            let idx = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            f(idx);
        }
    }
}

fn with_slot_stripes<R>(
    stripes: &[StripeLock; SLOT_STRIPE_COUNT],
    mask: StripeMask,
    f: impl FnOnce() -> R,
) -> R {
    if let Some(idx) = mask.single_stripe() {
        let _guard = stripes[idx].0.lock().unwrap_or_else(|e| e.into_inner());
        return f();
    }
    let mut guards: [Option<MutexGuard<'_, ()>>; SLOT_STRIPE_COUNT] =
        [const { None }; SLOT_STRIPE_COUNT];
    let mut len = 0usize;
    mask.for_each_ascending(|idx| {
        guards[len] = Some(stripes[idx].0.lock().unwrap_or_else(|e| e.into_inner()));
        len += 1;
    });
    let out = f();
    drop(guards);
    out
}

fn with_striped_tlas_lock<R>(
    tlas_needs_serial: bool,
    tlas_gate: &RwLock<()>,
    slot_stripes: &[StripeLock; SLOT_STRIPE_COUNT],
    stripes: StripeMask,
    has_tlas: bool,
    f: impl FnOnce() -> R,
) -> R {
    if tlas_needs_serial && has_tlas {
        let _excl = tlas_gate.write().unwrap_or_else(|e| e.into_inner());
        with_slot_stripes(slot_stripes, stripes, f)
    } else if tlas_needs_serial {
        let _shared = tlas_gate.read().unwrap_or_else(|e| e.into_inner());
        with_slot_stripes(slot_stripes, stripes, f)
    } else {
        with_slot_stripes(slot_stripes, stripes, f)
    }
}

#[inline]
fn copy_range_has_tlas(
    tlas_needs_serial: bool,
    tlas_slots: u32,
    src_slot: u32,
    dst_slot: u32,
) -> bool {
    tlas_needs_serial && (src_slot < tlas_slots || dst_slot < tlas_slots)
}

enum Set0Target<'a> {
    Direct {
        set: vk::DescriptorSet,
        direct_writes: &'a AtomicU64,
    },
    Buffered(&'a mut FrameSets),
}

struct Set0UpdateCtx<'a> {
    device: &'a VkDevice,
    target: Set0Target<'a>,
}

impl Set0UpdateCtx<'_> {
    fn apply(
        &mut self,
        writes: &mut [vk::WriteDescriptorSet<'_>],
        copies: &mut [vk::CopyDescriptorSet<'_>],
    ) {
        if writes.is_empty() && copies.is_empty() {
            return;
        }
        match &mut self.target {
            Set0Target::Direct { set, direct_writes } => {
                let cur_set = *set;
                let mut touched = 0u64;
                for w in writes.iter_mut() {
                    w.dst_set = cur_set;
                    touched += u64::from(w.descriptor_count);
                }
                for c in copies.iter_mut() {
                    c.src_set = cur_set;
                    c.dst_set = cur_set;
                    touched += u64::from(c.descriptor_count);
                }
                unsafe {
                    self.device.raw.update_descriptor_sets(writes, copies);
                }
                direct_writes.fetch_add(touched, Ordering::Relaxed);
            }
            Set0Target::Buffered(state) => {
                let cur_idx = state.current;
                let cur_set = state.entries[cur_idx].set;
                for w in writes.iter_mut() {
                    w.dst_set = cur_set;
                }
                for c in copies.iter_mut() {
                    c.src_set = cur_set;
                    c.dst_set = cur_set;
                }
                unsafe {
                    self.device.raw.update_descriptor_sets(writes, copies);
                }
                let mut touched = 0u64;
                for w in writes.iter() {
                    let count = w.descriptor_count;
                    touched += u64::from(count);
                    state.mark_dirty_others(cur_idx, w.dst_binding, w.dst_array_element, count);
                }
                for c in copies.iter() {
                    let count = c.descriptor_count;
                    touched += u64::from(count);
                    state.mark_dirty_others(cur_idx, c.dst_binding, c.dst_array_element, count);
                }
                state.writes += touched;
            }
        }
    }
}

enum NullWriteTarget {
    InitSet(vk::DescriptorSet),
    HeapSlot(DescHeapHandle, SlotMask),
}

struct FrameSet {
    set: vk::DescriptorSet,
    open_lists: u32,
    pending: Vec<(FenceHandle, u64)>,
    dirty_mask: Box<[u8]>,
    dirty: Vec<u32>,
}

struct FrameSets {
    current: usize,
    entries: Vec<FrameSet>,
    scratch_copies: Vec<vk::CopyDescriptorSet<'static>>,
    writes: u64,
    replayed: u64,
    flip_waits: u64,
    flip_skips: u64,
}

impl FrameSets {
    fn mark_dirty_others(&mut self, cur_idx: usize, binding: u32, first_elem: u32, count: u32) {
        if binding as usize >= SET0_BINDING_COUNT || count == 0 {
            return;
        }
        let bit = 1u8 << binding;
        let start = first_elem as usize;
        let end = start.saturating_add(count as usize);
        for (k, fs) in self.entries.iter_mut().enumerate() {
            if k == cur_idx {
                continue;
            }
            let clamped_end = end.min(fs.dirty_mask.len());
            for elem in start..clamped_end {
                let prev = fs.dirty_mask[elem];
                if (prev & bit) == 0 {
                    if prev == 0 {
                        fs.dirty.push(elem as u32);
                    }
                    fs.dirty_mask[elem] = prev | bit;
                }
            }
        }
    }
}

struct NullResources {
    buffer_id: BufferId,
    buffer: vk::Buffer,
    buffer_view: vk::BufferView,
    image_id: ImageId,
    image_view: vk::ImageView,
}

pub struct DescriptorManager {
    device: Arc<VkDevice>,
    resources: Arc<ResourceStore>,
    null_res: NullResources,
    set0_layout: vk::DescriptorSetLayout,
    set0_pool: vk::DescriptorPool,
    set0_handles: Box<[vk::DescriptorSet]>,
    sets: Mutex<FrameSets>,
    slot_stripes: Box<[StripeLock; SLOT_STRIPE_COUNT]>,
    tlas_needs_serial: bool,
    tlas_gate: RwLock<()>,
    direct_writes: AtomicU64,
    empty_set_layout: vk::DescriptorSetLayout,
    view_slots: u32,
    tlas_slots: u32,
    sampler_slots: u32,
    warn_budget: AtomicU32,
    samplers: RwLock<HashMap<SamplerKey, vk::Sampler>>,
    static_sampler_sets: RwLock<HashMap<Vec<(u32, SamplerKey)>, StaticSamplerSet>>,
    static_sampler_pools: Mutex<Vec<vk::DescriptorPool>>,
    pipeline_layouts: RwLock<HashMap<(u64, u64), vk::PipelineLayout>>,
    heaps: RwLock<HashMap<DescHeapHandle, Arc<DescHeapEntry>>>,
    next_heap_id: AtomicU32,
    tlas_by_va: RwLock<HashMap<u64, vk::AccelerationStructureKHR>>,
}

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

    fn get_heap_entry(&self, heap: DescHeapHandle) -> Option<Arc<DescHeapEntry>> {
        self.heaps.read().unwrap().get(&heap).cloned()
    }

    fn with_set0_lock<R>(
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

    fn update_set0_slot(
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

    fn warn_limited(&self, msg: impl std::fmt::Display) {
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

    pub fn get_or_create_sampler(&self, desc: &SamplerDesc) -> BackendResult<vk::Sampler> {
        let key = SamplerKey::from_desc(desc);
        {
            let cache = self.samplers.read().unwrap();
            if let Some(&sampler) = cache.get(&key) {
                return Ok(sampler);
            }
        }

        let (mag, min, mip, aniso, compare_enable, reduction) = decode_d3d12_filter(desc.filter);
        let (raw_border_color, wants_custom_border) = classify_border_color(desc.border_color);
        let custom_border = wants_custom_border && self.device.has_custom_border;
        let border_color = if wants_custom_border && !custom_border {
            fallback_standard_border_color(desc.border_color)
        } else {
            raw_border_color
        };
        let max_bias = self.device.max_sampler_lod_bias.abs();
        let mip_lod_bias = if desc.mip_lod_bias.is_finite() {
            desc.mip_lod_bias.clamp(-max_bias, max_bias)
        } else {
            0.0
        };

        let mut reduction_info =
            vk::SamplerReductionModeCreateInfo::default().reduction_mode(reduction);
        let mut custom_border_info = vk::SamplerCustomBorderColorCreateInfoEXT::default()
            .custom_border_color(vk::ClearColorValue {
                float32: desc.border_color,
            })
            .format(vk::Format::UNDEFINED);

        let mut info = vk::SamplerCreateInfo::default()
            .mag_filter(mag)
            .min_filter(min)
            .mipmap_mode(mip)
            .address_mode_u(d3d12_address_mode(desc.address_u))
            .address_mode_v(d3d12_address_mode(desc.address_v))
            .address_mode_w(d3d12_address_mode(desc.address_w))
            .mip_lod_bias(mip_lod_bias)
            .anisotropy_enable(self.device.has_sampler_anisotropy && aniso && desc.max_anisotropy > 1)
            .max_anisotropy(desc.max_anisotropy.clamp(1, 16) as f32)
            .compare_enable(compare_enable)
            .compare_op(d3d12_compare_op(desc.comparison_func))
            .min_lod(desc.min_lod)
            .max_lod(desc.max_lod.max(desc.min_lod))
            .border_color(border_color);

        if self.device.has_sampler_filter_minmax
            && reduction != vk::SamplerReductionMode::WEIGHTED_AVERAGE
        {
            info = info.push_next(&mut reduction_info);
        }
        if custom_border {
            info = info.push_next(&mut custom_border_info);
        }

        let created = unsafe {
            self.device
                .raw
                .create_sampler(&info, None)
                .map_err(|e| vk_err("create sampler", e))?
        };

        let mut cache = self.samplers.write().unwrap();
        if let Some(&existing) = cache.get(&key) {
            unsafe {
                self.device.raw.destroy_sampler(created, None);
            }
            return Ok(existing);
        }
        cache.insert(key, created);
        Ok(created)
    }

    pub fn get_or_create_static_sampler_set(
        &self,
        samplers: &[StaticSamplerDesc],
    ) -> BackendResult<StaticSamplerSet> {
        let mut key = Vec::with_capacity(samplers.len());
        let already_ordered = samplers
            .windows(2)
            .all(|w| w[0].shader_register < w[1].shader_register);
        if already_ordered {
            for s in samplers {
                key.push((s.shader_register, SamplerKey::from_desc(&static_to_sampler_desc(s))));
            }
        } else {
            let mut ordered: Vec<&StaticSamplerDesc> = samplers.iter().collect();
            ordered.sort_by_key(|s| s.shader_register);
            ordered.dedup_by_key(|s| s.shader_register);
            for s in ordered {
                key.push((s.shader_register, SamplerKey::from_desc(&static_to_sampler_desc(s))));
            }
        }

        {
            let cache = self.static_sampler_sets.read().unwrap();
            if let Some(&existing) = cache.get(&key) {
                return Ok(existing);
            }
        }

        let mut resolved = Vec::with_capacity(key.len());
        if already_ordered {
            for s in samplers {
                let vk_sampler = self.get_or_create_sampler(&static_to_sampler_desc(s))?;
                resolved.push((s.shader_register, vk_sampler));
            }
        } else {
            let mut ordered: Vec<&StaticSamplerDesc> = samplers.iter().collect();
            ordered.sort_by_key(|s| s.shader_register);
            ordered.dedup_by_key(|s| s.shader_register);
            for s in ordered {
                let vk_sampler = self.get_or_create_sampler(&static_to_sampler_desc(s))?;
                resolved.push((s.shader_register, vk_sampler));
            }
        }

        let mut cache = self.static_sampler_sets.write().unwrap();
        if let Some(&existing) = cache.get(&key) {
            return Ok(existing);
        }

        let sampler_handles: Vec<[vk::Sampler; 1]> = resolved.iter().map(|&(_, s)| [s]).collect();
        let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = resolved
            .iter()
            .enumerate()
            .map(|(i, &(reg, _))| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(reg)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .stage_flags(vk::ShaderStageFlags::ALL)
                    .immutable_samplers(&sampler_handles[i])
            })
            .collect();

        let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let layout = unsafe {
            self.device
                .raw
                .create_descriptor_set_layout(&layout_info, None)
                .map_err(|e| vk_err("create static sampler set layout", e))?
        };

        let set = match self.alloc_static_sampler_set(layout) {
            Ok(s) => s,
            Err(err) => {
                unsafe {
                    self.device.raw.destroy_descriptor_set_layout(layout, None);
                }
                return Err(err);
            }
        };

        let result = StaticSamplerSet { layout, set };
        cache.insert(key, result);
        Ok(result)
    }

    pub fn create_pipeline_layout(
        &self,
        stage0_samplers: &[StaticSamplerDesc],
        ps_samplers: &[StaticSamplerDesc],
    ) -> BackendResult<(
        vk::PipelineLayout,
        Option<vk::DescriptorSet>,
        Option<vk::DescriptorSet>,
    )> {
        let s1 = if stage0_samplers.is_empty() {
            None
        } else {
            Some(self.get_or_create_static_sampler_set(stage0_samplers)?)
        };
        let s2 = if ps_samplers.is_empty() {
            None
        } else {
            Some(self.get_or_create_static_sampler_set(ps_samplers)?)
        };

        let l1 = s1.map_or(self.empty_set_layout, |s| s.layout);
        let l2 = s2.map_or(self.empty_set_layout, |s| s.layout);
        let layout = self.get_or_create_pipeline_layout_raw(l1, l2)?;
        Ok((layout, s1.map(|s| s.set), s2.map(|s| s.set)))
    }

    pub fn create_pre_rast_pipeline_layout(
        &self,
        stage0_samplers: &[StaticSamplerDesc],
    ) -> BackendResult<vk::PipelineLayout> {
        let l1 = if stage0_samplers.is_empty() {
            self.empty_set_layout
        } else {
            self.get_or_create_static_sampler_set(stage0_samplers)?.layout
        };
        self.get_or_create_pipeline_layout_raw(l1, vk::DescriptorSetLayout::null())
    }

    pub fn create_frag_pipeline_layout(
        &self,
        ps_samplers: &[StaticSamplerDesc],
    ) -> BackendResult<vk::PipelineLayout> {
        let l2 = if ps_samplers.is_empty() {
            self.empty_set_layout
        } else {
            self.get_or_create_static_sampler_set(ps_samplers)?.layout
        };
        self.get_or_create_pipeline_layout_raw(vk::DescriptorSetLayout::null(), l2)
    }

    fn get_or_create_pipeline_layout_raw(
        &self,
        l1: vk::DescriptorSetLayout,
        l2: vk::DescriptorSetLayout,
    ) -> BackendResult<vk::PipelineLayout> {
        let key = (l1.as_raw(), l2.as_raw());
        {
            let cache = self.pipeline_layouts.read().unwrap();
            if let Some(&layout) = cache.get(&key) {
                return Ok(layout);
            }
        }

        let set_layouts = [self.set0_layout, l1, l2];
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::ALL)
            .offset(0)
            .size(PUSH_CONSTANTS_SIZE)];
        let flags = if self.device.has_gpl {
            vk::PipelineLayoutCreateFlags::INDEPENDENT_SETS_EXT
        } else {
            vk::PipelineLayoutCreateFlags::empty()
        };
        let info = vk::PipelineLayoutCreateInfo::default()
            .flags(flags)
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);

        let created = unsafe {
            self.device
                .raw
                .create_pipeline_layout(&info, None)
                .map_err(|e| vk_err("create pipeline layout", e))?
        };

        let mut cache = self.pipeline_layouts.write().unwrap();
        let layout = if let Some(&existing) = cache.get(&key) {
            unsafe {
                self.device.raw.destroy_pipeline_layout(created, None);
            }
            existing
        } else {
            cache.insert(key, created);
            created
        };
        Ok(layout)
    }

    pub fn create_descriptor_heap(
        &self,
        kind: DescHeapKind,
        count: u32,
    ) -> BackendResult<(DescHeapHandle, DescHeapInfo)> {
        let clamped = match kind {
            DescHeapKind::View => count.min(self.view_slots),
            DescHeapKind::Sampler => count.min(self.sampler_slots),
        };
        let idx = self.next_heap_id.fetch_add(1, Ordering::Relaxed);
        let handle = DescHeapHandle::from_parts(idx, 1);
        let entry = Arc::new(DescHeapEntry {
            kind,
            count: clamped,
            slots: SlotMasks::new(clamped as usize),
        });
        self.heaps.write().unwrap().insert(handle, entry);
        let info = DescHeapInfo {
            gpu_base: handle.raw(),
            descriptor_stride: 32,
            count: clamped,
            kind,
        };
        Ok((handle, info))
    }

    pub fn destroy_descriptor_heap(&self, heap: DescHeapHandle) {
        self.heaps.write().unwrap().remove(&heap);
    }

    pub fn register_tlas_handle(&self, gpu_va: u64, accel: vk::AccelerationStructureKHR) {
        if gpu_va != 0 {
            self.tlas_by_va.write().unwrap().insert(gpu_va, accel);
        }
    }

    pub fn unregister_tlas_handle(&self, gpu_va: u64, accel: vk::AccelerationStructureKHR) {
        let mut map = self.tlas_by_va.write().unwrap();
        if map.get(&gpu_va) == Some(&accel) {
            map.remove(&gpu_va);
        }
    }

    pub fn write_cbv(&self, heap: DescHeapHandle, slot: u32, desc: &CbvDesc) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_cbv slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }
        if desc.buffer_location == 0 || desc.size_in_bytes == 0 {
            self.write_null_buffer(heap, slot);
            return;
        }
        let resolved = self
            .resources
            .resolve_buffer_va(desc.buffer_location)
            .map(|(buffer, offset, max_range)| {
                let (aligned_offset, range) = resolve_cbv_range(
                    offset,
                    max_range,
                    desc.size_in_bytes,
                    self.device.min_storage_buffer_offset_alignment,
                );
                (buffer, aligned_offset, range)
            });
        if let Some((buffer, offset, range)) = resolved {
            let info = [vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(offset)
                .range(if range == 0 { vk::WHOLE_SIZE } else { range })];
            let mut write = vk::WriteDescriptorSet::default()
                .dst_binding(BIND_STORAGE_BUFFER)
                .dst_array_element(slot)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info);
            self.update_set0_slot(
                heap,
                slot,
                SlotMask::STORAGE_BUFFER,
                std::slice::from_mut(&mut write),
            );
        } else {
            self.write_null_buffer(heap, slot);
        }
    }

    pub fn write_srv_buffer(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferSrvDesc,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_srv_buffer slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }

        let Some(entry) = self.resources.get_buffer(buffer) else {
            self.write_null_buffer(heap, slot);
            return;
        };

        let is_raw = (desc.flags & 1) != 0;
        let is_typed =
            !is_raw && desc.structure_byte_stride == 0 && desc.format != DxgiFormat::UNKNOWN;
        if is_typed {
            let vk_fmt = dxgi_to_vk_format(desc.format, false);
            let bpe = dxgi_format_bytes(desc.format).max(1) as u64;
            let offset = if desc.byte_offset != 0 {
                desc.byte_offset
            } else {
                desc.first_element.saturating_mul(bpe)
            };
            if offset >= entry.desc.width {
                self.write_null_srv(heap, slot, 1, desc.format);
                return;
            }
            let avail = entry.desc.width.saturating_sub(offset);
            let range = if desc.num_elements == 0 {
                vk::WHOLE_SIZE
            } else {
                (desc.num_elements as u64).saturating_mul(bpe).min(avail)
            };
            if range == 0 {
                self.write_null_srv(heap, slot, 1, desc.format);
                return;
            }
            match self
                .resources
                .get_or_create_buffer_view(buffer, vk_fmt, offset, range)
            {
                Ok(view) => {
                    let views = [view];
                    let align = self.device.min_storage_buffer_offset_alignment.max(1);
                    let aligned_offset = (offset / align) * align;
                    let delta = offset - aligned_offset;
                    let buf_avail = entry.desc.width.saturating_sub(aligned_offset);
                    let raw_buf_range = if desc.num_elements == 0 {
                        vk::WHOLE_SIZE
                    } else {
                        (desc.num_elements as u64)
                            .saturating_mul(bpe)
                            .saturating_add(delta)
                            .min(buf_avail)
                    };
                    let buf_range = clamp_storage_buffer_range(
                        raw_buf_range,
                        buf_avail,
                        self.device.max_storage_buffer_range,
                    );
                    let buf_info = [vk::DescriptorBufferInfo::default()
                        .buffer(entry.buffer)
                        .offset(aligned_offset)
                        .range(buf_range)];
                    let mut writes = [vk::WriteDescriptorSet::default(); 2];
                    writes[0] = vk::WriteDescriptorSet::default()
                        .dst_binding(BIND_UNIFORM_TEXEL)
                        .dst_array_element(slot)
                        .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .texel_buffer_view(&views);
                    let mut len = 1usize;
                    let mut mask = SlotMask::UNIFORM_TEXEL;
                    if buf_avail > 0 && buf_range != 0 {
                        writes[len] = vk::WriteDescriptorSet::default()
                            .dst_binding(BIND_STORAGE_BUFFER)
                            .dst_array_element(slot)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&buf_info);
                        len += 1;
                        mask |= SlotMask::STORAGE_BUFFER;
                    }
                    self.update_set0_slot(heap, slot, mask, &mut writes[..len]);
                }
                Err(e) => {
                    self.warn_limited(format_args!(
                        "write_srv_buffer view failed slot={slot} fmt={vk_fmt:?}: {e}"
                    ));
                }
            }
            return;
        }

        let elem_size = if desc.structure_byte_stride > 0 {
            desc.structure_byte_stride as u64
        } else if is_raw {
            4
        } else {
            dxgi_format_bytes(desc.format).max(4) as u64
        };
        let offset = if desc.byte_offset != 0 {
            desc.byte_offset
        } else {
            desc.first_element.saturating_mul(elem_size)
        };
        let clamped_offset = offset.min(entry.desc.width);
        let align = self.device.min_storage_buffer_offset_alignment.max(1);
        let aligned_offset = (clamped_offset / align) * align;
        let delta = clamped_offset - aligned_offset;
        let avail = entry.desc.width.saturating_sub(aligned_offset);
        let range = if desc.num_elements == 0 {
            vk::WHOLE_SIZE
        } else {
            (desc.num_elements as u64)
                .saturating_mul(elem_size)
                .saturating_add(delta)
                .min(avail)
        };
        if range == 0 || avail == 0 {
            self.write_null_buffer(heap, slot);
            return;
        }
        let buf_range =
            clamp_storage_buffer_range(range, avail, self.device.max_storage_buffer_range);
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(entry.buffer)
            .offset(aligned_offset)
            .range(buf_range)];
        let mut write = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_STORAGE_BUFFER)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info);
        self.update_set0_slot(
            heap,
            slot,
            SlotMask::STORAGE_BUFFER,
            std::slice::from_mut(&mut write),
        );
    }

    pub fn write_srv_image(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        image: ImageId,
        desc: &ImageSrvDesc,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_srv_image slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }
        let Some(entry) = self.resources.get_image(image) else {
            self.write_null_srv(heap, slot, desc.dimension, desc.format);
            return;
        };

        let is_depth_img = entry
            .aspect
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
        let eff_dxgi = if desc.format == DxgiFormat::UNKNOWN {
            entry.desc.format
        } else {
            desc.format
        };
        let mut vk_fmt = if desc.format == DxgiFormat::UNKNOWN || is_depth_img {
            entry.vk_format
        } else {
            dxgi_to_vk_format(desc.format, false)
        };
        let view_type = srv_dimension_to_vk(desc.dimension);
        let aspect = resolve_image_aspect(entry.aspect, vk_fmt, desc.format, desc.plane_slice);
        let mip_count = if desc.mip_levels == 0 || desc.mip_levels == u32::MAX {
            vk::REMAINING_MIP_LEVELS
        } else {
            desc.mip_levels
        };
        let base_layer = if view_type == vk::ImageViewType::TYPE_3D {
            0
        } else {
            desc.first_array_slice
        };
        let layer_count = resolve_srv_layer_count(
            view_type,
            base_layer,
            desc.array_size,
            entry.desc.depth_or_array_size as u32,
        );
        let mut swizzle = decode_component_mapping(desc.component_mapping, aspect);
        if (vk_fmt == vk::Format::A8_UNORM_KHR || eff_dxgi == DxgiFormat::A8_UNORM)
            && !self.device.has_maintenance5
        {
            vk_fmt = vk::Format::R8_UNORM;
            swizzle = vk::ComponentMapping {
                r: vk::ComponentSwizzle::ZERO,
                g: vk::ComponentSwizzle::ZERO,
                b: vk::ComponentSwizzle::ZERO,
                a: vk::ComponentSwizzle::R,
            };
        }
        if matches!(eff_dxgi.0, 88 | 92 | 93) {
            swizzle.a = vk::ComponentSwizzle::ONE;
        }
        let srv_layout = vk::ImageLayout::GENERAL;

        match self.resources.get_or_create_image_view_with_usage(
            image,
            view_type,
            vk_fmt,
            aspect,
            desc.most_detailed_mip,
            mip_count,
            base_layer,
            layer_count,
            swizzle,
            vk::ImageUsageFlags::SAMPLED,
        ) {
            Ok(view) => {
                let info = [vk::DescriptorImageInfo::default()
                    .image_view(view)
                    .image_layout(srv_layout)];
                let mut write = vk::WriteDescriptorSet::default()
                    .dst_binding(BIND_SAMPLED_IMAGE)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&info);
                self.update_set0_slot(
                    heap,
                    slot,
                    SlotMask::SAMPLED_IMAGE,
                    std::slice::from_mut(&mut write),
                );
            }
            Err(e) => {
                self.warn_limited(format_args!(
                    "write_srv_image view failed slot={slot} fmt={vk_fmt:?} view_type={view_type:?}: {e}"
                ));
            }
        }
    }

    pub fn write_srv_accel_struct(&self, heap: DescHeapHandle, slot: u32, tlas_gpu_va: u64) {
        if !self.device.has_ray_query {
            return;
        }
        if slot >= self.tlas_slots {
            self.warn_limited(format_args!(
                "write_srv_accel_struct slot {slot} >= tlas_slots {}",
                self.tlas_slots
            ));
            return;
        }
        let accel = self
            .tlas_by_va
            .read()
            .unwrap()
            .get(&tlas_gpu_va)
            .copied()
            .unwrap_or(vk::AccelerationStructureKHR::null());
        if accel == vk::AccelerationStructureKHR::null() && !self.device.has_robustness2 {
            self.update_set0_slot(heap, slot, SlotMask::EMPTY, &mut []);
            return;
        }
        let accels = [accel];
        let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(&accels);
        let mut write = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_TLAS)
            .dst_array_element(slot)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .push_next(&mut as_write);
        self.update_set0_slot(heap, slot, SlotMask::TLAS, std::slice::from_mut(&mut write));
    }

    pub fn write_uav_buffer(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferUavDesc,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_uav_buffer slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }

        let Some(entry) = self.resources.get_buffer(buffer) else {
            self.write_null_buffer(heap, slot);
            return;
        };

        let is_raw = (desc.flags & 1) != 0;
        let is_typed =
            !is_raw && desc.structure_byte_stride == 0 && desc.format != DxgiFormat::UNKNOWN;
        if is_typed {
            let vk_fmt = dxgi_to_vk_format(desc.format, false);
            let bpe = dxgi_format_bytes(desc.format).max(1) as u64;
            let offset = desc.first_element.saturating_mul(bpe);
            if offset >= entry.desc.width {
                self.write_null_uav(heap, slot, 1, desc.format);
                return;
            }
            let avail = entry.desc.width.saturating_sub(offset);
            let range = if desc.num_elements == 0 {
                vk::WHOLE_SIZE
            } else {
                (desc.num_elements as u64).saturating_mul(bpe).min(avail)
            };
            if range == 0 {
                self.write_null_uav(heap, slot, 1, desc.format);
                return;
            }
            match self
                .resources
                .get_or_create_buffer_view(buffer, vk_fmt, offset, range)
            {
                Ok(view) => {
                    let views = [view];
                    let align = self.device.min_storage_buffer_offset_alignment.max(1);
                    let aligned_offset = (offset / align) * align;
                    let delta = offset - aligned_offset;
                    let buf_avail = entry.desc.width.saturating_sub(aligned_offset);
                    let raw_buf_range = if desc.num_elements == 0 {
                        vk::WHOLE_SIZE
                    } else {
                        (desc.num_elements as u64)
                            .saturating_mul(bpe)
                            .saturating_add(delta)
                            .min(buf_avail)
                    };
                    let buf_range = clamp_storage_buffer_range(
                        raw_buf_range,
                        buf_avail,
                        self.device.max_storage_buffer_range,
                    );
                    let buf_info = [vk::DescriptorBufferInfo::default()
                        .buffer(entry.buffer)
                        .offset(aligned_offset)
                        .range(buf_range)];
                    let mut writes = [vk::WriteDescriptorSet::default(); 3];
                    writes[0] = vk::WriteDescriptorSet::default()
                        .dst_binding(BIND_STORAGE_TEXEL)
                        .dst_array_element(slot)
                        .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                        .texel_buffer_view(&views);
                    writes[1] = vk::WriteDescriptorSet::default()
                        .dst_binding(BIND_UNIFORM_TEXEL)
                        .dst_array_element(slot)
                        .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .texel_buffer_view(&views);
                    let mut len = 2usize;
                    let mut mask = SlotMask::STORAGE_TEXEL | SlotMask::UNIFORM_TEXEL;
                    if buf_avail > 0 && buf_range != 0 {
                        writes[len] = vk::WriteDescriptorSet::default()
                            .dst_binding(BIND_STORAGE_BUFFER)
                            .dst_array_element(slot)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&buf_info);
                        len += 1;
                        mask |= SlotMask::STORAGE_BUFFER;
                    }
                    self.update_set0_slot(heap, slot, mask, &mut writes[..len]);
                }
                Err(e) => {
                    self.warn_limited(format_args!(
                        "write_uav_buffer view failed slot={slot} fmt={vk_fmt:?}: {e}"
                    ));
                }
            }
            return;
        }

        let elem_size = if desc.structure_byte_stride > 0 {
            desc.structure_byte_stride as u64
        } else if is_raw {
            4
        } else {
            dxgi_format_bytes(desc.format).max(4) as u64
        };
        let clamped_offset = desc
            .first_element
            .saturating_mul(elem_size)
            .min(entry.desc.width);
        let align = self.device.min_storage_buffer_offset_alignment.max(1);
        let aligned_offset = (clamped_offset / align) * align;
        let delta = clamped_offset - aligned_offset;
        let avail = entry.desc.width.saturating_sub(aligned_offset);
        let range = if desc.num_elements == 0 {
            vk::WHOLE_SIZE
        } else {
            (desc.num_elements as u64)
                .saturating_mul(elem_size)
                .saturating_add(delta)
                .min(avail)
        };
        if range == 0 || avail == 0 {
            self.write_null_buffer(heap, slot);
            return;
        }
        let buf_range =
            clamp_storage_buffer_range(range, avail, self.device.max_storage_buffer_range);
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(entry.buffer)
            .offset(aligned_offset)
            .range(buf_range)];
        let mut write = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_STORAGE_BUFFER)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info);
        self.update_set0_slot(
            heap,
            slot,
            SlotMask::STORAGE_BUFFER,
            std::slice::from_mut(&mut write),
        );
    }

    pub fn write_uav_image(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        image: ImageId,
        desc: &ImageUavDesc,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_uav_image slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }
        let Some(entry) = self.resources.get_image(image) else {
            self.write_null_uav(heap, slot, desc.dimension, desc.format);
            return;
        };

        let vk_fmt = if desc.format == DxgiFormat::UNKNOWN {
            entry.vk_format
        } else {
            dxgi_to_vk_format(
                desc.format,
                entry.aspect.contains(vk::ImageAspectFlags::DEPTH),
            )
        };
        let (view_type, base_layer, layer_count) = resolve_uav_view_layers(
            uav_dimension_to_vk(desc.dimension),
            desc.first_array_slice,
            desc.array_size,
        );
        let aspect = resolve_image_aspect(entry.aspect, vk_fmt, desc.format, desc.plane_slice);

        match self.resources.get_or_create_image_view_with_usage(
            image,
            view_type,
            vk_fmt,
            aspect,
            desc.mip_slice,
            1,
            base_layer,
            layer_count,
            vk::ComponentMapping::default(),
            vk::ImageUsageFlags::STORAGE,
        ) {
            Ok(view) => {
                let storage_info = [vk::DescriptorImageInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::GENERAL)];
                let sampled_info = if entry.usage.contains(vk::ImageUsageFlags::SAMPLED) {
                    self.resources
                        .get_or_create_image_view_with_usage(
                            image,
                            view_type,
                            vk_fmt,
                            aspect,
                            desc.mip_slice,
                            1,
                            base_layer,
                            layer_count,
                            vk::ComponentMapping::default(),
                            vk::ImageUsageFlags::SAMPLED,
                        )
                        .ok()
                        .map(|sv| {
                            [vk::DescriptorImageInfo::default()
                                .image_view(sv)
                                .image_layout(vk::ImageLayout::GENERAL)]
                        })
                } else {
                    None
                };
                let mut writes = [vk::WriteDescriptorSet::default(); 2];
                writes[0] = vk::WriteDescriptorSet::default()
                    .dst_binding(BIND_STORAGE_IMAGE)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&storage_info);
                let mut len = 1usize;
                let mut mask = SlotMask::STORAGE_IMAGE;
                if let Some(ref s_info) = sampled_info {
                    writes[len] = vk::WriteDescriptorSet::default()
                        .dst_binding(BIND_SAMPLED_IMAGE)
                        .dst_array_element(slot)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(s_info);
                    len += 1;
                    mask |= SlotMask::SAMPLED_IMAGE;
                }
                self.update_set0_slot(heap, slot, mask, &mut writes[..len]);
            }
            Err(e) => {
                self.warn_limited(format_args!(
                    "write_uav_image view failed slot={slot} fmt={vk_fmt:?} view_type={view_type:?}: {e}"
                ));
            }
        }
    }

    pub fn write_null_srv(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        dimension: u32,
        format: DxgiFormat,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_null_srv slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }
        let mask = match dimension {
            1 if format != DxgiFormat::UNKNOWN => {
                SlotMask::UNIFORM_TEXEL | SlotMask::STORAGE_BUFFER
            }
            1 => SlotMask::STORAGE_BUFFER | SlotMask::UNIFORM_TEXEL,
            11 if self.device.has_ray_query
                && self.device.has_robustness2
                && slot < self.tlas_slots =>
            {
                SlotMask::TLAS
            }
            11 => SlotMask::EMPTY,
            _ => SlotMask::SAMPLED_IMAGE,
        };
        self.write_all_null_views(heap, slot, mask);
    }

    pub fn write_null_uav(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        dimension: u32,
        format: DxgiFormat,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_null_uav slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }
        let mask = match dimension {
            1 if format != DxgiFormat::UNKNOWN => {
                SlotMask::STORAGE_TEXEL | SlotMask::UNIFORM_TEXEL | SlotMask::STORAGE_BUFFER
            }
            1 => SlotMask::STORAGE_BUFFER | SlotMask::STORAGE_TEXEL | SlotMask::UNIFORM_TEXEL,
            _ => SlotMask::STORAGE_IMAGE | SlotMask::SAMPLED_IMAGE,
        };
        self.write_all_null_views(heap, slot, mask);
    }

    pub fn write_sampler(&self, heap: DescHeapHandle, slot: u32, desc: &SamplerDesc) {
        if slot >= self.sampler_slots {
            self.warn_limited(format_args!(
                "write_sampler slot {slot} >= sampler_slots {}",
                self.sampler_slots
            ));
            return;
        }
        let Ok(sampler) = self.get_or_create_sampler(desc) else {
            return;
        };
        let info = [vk::DescriptorImageInfo::default().sampler(sampler)];
        let mut write = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_SAMPLER_HEAP)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(&info);
        self.update_set0_slot(
            heap,
            slot,
            SlotMask::SAMPLER,
            std::slice::from_mut(&mut write),
        );
    }

    pub fn copy_descriptors_simple(
        &self,
        dst_heap: DescHeapHandle,
        dst_slot: u32,
        src_heap: DescHeapHandle,
        src_slot: u32,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        let (src_entry, dst_entry) = {
            let heaps = self.heaps.read().unwrap();
            let Some(s) = heaps.get(&src_heap).cloned() else {
                return;
            };
            let Some(d) = heaps.get(&dst_heap).cloned() else {
                return;
            };
            (s, d)
        };
        if src_entry.kind != dst_entry.kind {
            return;
        }
        let max_count = count
            .min(src_entry.count.saturating_sub(src_slot))
            .min(dst_entry.count.saturating_sub(dst_slot));
        if max_count == 0 {
            return;
        }

        const BINDING_BITS: [(SlotMask, u32); 7] = [
            (SlotMask::SAMPLED_IMAGE, BIND_SAMPLED_IMAGE),
            (SlotMask::STORAGE_IMAGE, BIND_STORAGE_IMAGE),
            (SlotMask::STORAGE_BUFFER, BIND_STORAGE_BUFFER),
            (SlotMask::UNIFORM_TEXEL, BIND_UNIFORM_TEXEL),
            (SlotMask::STORAGE_TEXEL, BIND_STORAGE_TEXEL),
            (SlotMask::TLAS, BIND_TLAS),
            (SlotMask::SAMPLER, BIND_SAMPLER_HEAP),
        ];

        let mut stripes = StripeMask::default();
        stripes.insert_range(src_slot, max_count);
        stripes.insert_range(dst_slot, max_count);
        let has_tlas =
            copy_range_has_tlas(self.tlas_needs_serial, self.tlas_slots, src_slot, dst_slot);

        if max_count == 1 {
            self.with_set0_lock(stripes, has_tlas, |ctx| {
                let mask = src_entry.slots.load(src_slot as usize);
                if !mask.is_empty() && src_slot != dst_slot {
                    let mut copies = [vk::CopyDescriptorSet::default(); 7];
                    let mut len = 0usize;
                    for (bit, binding) in BINDING_BITS {
                        if !mask.contains(bit) {
                            continue;
                        }
                        if bit == SlotMask::TLAS
                            && (src_slot >= self.tlas_slots || dst_slot >= self.tlas_slots)
                        {
                            continue;
                        }
                        copies[len] = vk::CopyDescriptorSet::default()
                            .src_binding(binding)
                            .src_array_element(src_slot)
                            .dst_binding(binding)
                            .dst_array_element(dst_slot)
                            .descriptor_count(1);
                        len += 1;
                    }
                    if len > 0 {
                        ctx.apply(&mut [], &mut copies[..len]);
                    }
                }
                dst_entry.slots.store(dst_slot as usize, mask);
            });
            return;
        }

        let mut src_masks = Vec::with_capacity(max_count as usize);
        let mut copies = Vec::with_capacity(max_count as usize);
        self.with_set0_lock(stripes, has_tlas, |ctx| {
            for s in src_slot..src_slot + max_count {
                src_masks.push(src_entry.slots.load(s as usize));
            }
            let reverse = dst_slot > src_slot;
            for step in 0..max_count as usize {
                let i = if reverse {
                    max_count as usize - 1 - step
                } else {
                    step
                };
                let mask = src_masks[i];
                if mask.is_empty() {
                    continue;
                }
                let s_idx = src_slot + i as u32;
                let d_idx = dst_slot + i as u32;
                if s_idx == d_idx {
                    continue;
                }
                for (bit, binding) in BINDING_BITS {
                    if !mask.contains(bit) {
                        continue;
                    }
                    if bit == SlotMask::TLAS
                        && (s_idx >= self.tlas_slots || d_idx >= self.tlas_slots)
                    {
                        continue;
                    }
                    copies.push(
                        vk::CopyDescriptorSet::default()
                            .src_binding(binding)
                            .src_array_element(s_idx)
                            .dst_binding(binding)
                            .dst_array_element(d_idx)
                            .descriptor_count(1),
                    );
                }
            }
            if !copies.is_empty() {
                ctx.apply(&mut [], &mut copies);
            }
            for (i, &mask) in src_masks.iter().enumerate() {
                dst_entry.slots.store(dst_slot as usize + i, mask);
            }
        });
    }

    fn write_all_null_views(&self, heap: DescHeapHandle, slot: u32, mask: SlotMask) {
        self.write_all_null_views_target(NullWriteTarget::HeapSlot(heap, mask), slot);
    }

    fn write_all_null_views_target(&self, target: NullWriteTarget, slot: u32) {
        let img_info = [vk::DescriptorImageInfo::default()
            .image_view(self.null_res.image_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let buf_info = [vk::DescriptorBufferInfo::default()
            .buffer(self.null_res.buffer)
            .offset(0)
            .range(NULL_BUFFER_SIZE)];
        let texel_views = [self.null_res.buffer_view];
        let accels = [vk::AccelerationStructureKHR::null()];
        let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(&accels);
        let mut writes = [vk::WriteDescriptorSet::default(); 6];
        writes[0] = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_SAMPLED_IMAGE)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&img_info);
        writes[1] = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_STORAGE_IMAGE)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&img_info);
        writes[2] = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_STORAGE_BUFFER)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&buf_info);
        writes[3] = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_UNIFORM_TEXEL)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
            .texel_buffer_view(&texel_views);
        writes[4] = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_STORAGE_TEXEL)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
            .texel_buffer_view(&texel_views);
        let mut len = 5usize;
        if self.device.has_ray_query && self.device.has_robustness2 && slot < self.tlas_slots {
            writes[len] = vk::WriteDescriptorSet::default()
                .dst_binding(BIND_TLAS)
                .dst_array_element(slot)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .push_next(&mut as_write);
            len += 1;
        } else if !self.device.has_ray_query && slot == 0 {
            writes[len] = vk::WriteDescriptorSet::default()
                .dst_binding(BIND_TLAS)
                .dst_array_element(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_info);
            len += 1;
        }
        match target {
            NullWriteTarget::InitSet(set) => {
                for w in &mut writes[..len] {
                    w.dst_set = set;
                }
                unsafe {
                    self.device.raw.update_descriptor_sets(&writes[..len], &[]);
                }
            }
            NullWriteTarget::HeapSlot(heap, mask) => {
                self.update_set0_slot(heap, slot, mask, &mut writes[..len]);
            }
        }
    }

    fn write_null_buffer(&self, heap: DescHeapHandle, slot: u32) {
        self.write_all_null_views(
            heap,
            slot,
            SlotMask::STORAGE_BUFFER | SlotMask::UNIFORM_TEXEL | SlotMask::STORAGE_TEXEL,
        );
    }

    fn alloc_static_sampler_set(
        &self,
        layout: vk::DescriptorSetLayout,
    ) -> BackendResult<vk::DescriptorSet> {
        let mut pools = self.static_sampler_pools.lock().unwrap();
        let layouts = [layout];
        if let Some(&pool) = pools.last() {
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            if let Ok(sets) = unsafe { self.device.raw.allocate_descriptor_sets(&info) } {
                return Ok(sets[0]);
            }
        }

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLER)
            .descriptor_count(256 * 64)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(256)
            .pool_sizes(&pool_sizes);
        let new_pool = unsafe {
            self.device
                .raw
                .create_descriptor_pool(&pool_info, None)
                .map_err(|e| vk_err("create static sampler pool", e))?
        };
        pools.push(new_pool);

        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(new_pool)
            .set_layouts(&layouts);
        let sets = unsafe {
            self.device
                .raw
                .allocate_descriptor_sets(&info)
                .map_err(|e| vk_err("allocate static sampler set", e))?
        };
        Ok(sets[0])
    }
}

impl Drop for DescriptorManager {
    fn drop(&mut self) {
        unsafe {
            for &layout in self.pipeline_layouts.get_mut().unwrap().values() {
                self.device.raw.destroy_pipeline_layout(layout, None);
            }
            for &ss in self.static_sampler_sets.get_mut().unwrap().values() {
                self.device
                    .raw
                    .destroy_descriptor_set_layout(ss.layout, None);
            }
            for &pool in self.static_sampler_pools.get_mut().unwrap().iter() {
                self.device.raw.destroy_descriptor_pool(pool, None);
            }
            for &sampler in self.samplers.get_mut().unwrap().values() {
                self.device.raw.destroy_sampler(sampler, None);
            }
            self.device
                .raw
                .destroy_descriptor_set_layout(self.empty_set_layout, None);
            self.device
                .raw
                .destroy_descriptor_pool(self.set0_pool, None);
            self.device
                .raw
                .destroy_descriptor_set_layout(self.set0_layout, None);
        }
        self.resources.destroy_image(self.null_res.image_id);
        self.resources.destroy_buffer(self.null_res.buffer_id);
    }
}

fn create_null_resources(resources: &ResourceStore) -> BackendResult<NullResources> {
    let buffer_id = resources.create_buffer(
        MemoryKind::Upload,
        MemoryPool::Upload,
        NULL_BUFFER_SIZE,
        true,
        false,
    )?;
    if let Some(ptr) = resources.buffer_mapped_ptr(buffer_id) {
        unsafe {
            std::ptr::write_bytes(ptr, 0, NULL_BUFFER_SIZE as usize);
        }
    }
    let buffer = resources
        .get_buffer(buffer_id)
        .ok_or(BackendError::InvalidHandle("buffer"))?
        .buffer;
    let buffer_view = match resources.get_or_create_buffer_view(
        buffer_id,
        vk::Format::R32_UINT,
        0,
        NULL_BUFFER_SIZE,
    ) {
        Ok(v) => v,
        Err(e) => {
            resources.destroy_buffer(buffer_id);
            return Err(e);
        }
    };
    let img_desc = ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: 1,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 0,
        flags: 0x4,
    };
    let image_id = match resources.create_image(MemoryPool::Textures, &img_desc, 0, &[], None) {
        Ok(id) => id,
        Err(e) => {
            resources.destroy_buffer(buffer_id);
            return Err(e);
        }
    };
    let image_view = match resources.get_or_create_image_view(
        image_id,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageAspectFlags::COLOR,
        0,
        1,
        0,
        1,
        vk::ComponentMapping::default(),
    ) {
        Ok(v) => v,
        Err(e) => {
            resources.destroy_image(image_id);
            resources.destroy_buffer(buffer_id);
            return Err(e);
        }
    };
    Ok(NullResources {
        buffer_id,
        buffer,
        buffer_view,
        image_id,
        image_view,
    })
}

fn vk_err(op: &str, err: vk::Result) -> BackendError {
    BackendError::Driver {
        code: err.as_raw() as i64,
        message: format!("{op}: {err:?}"),
    }
}

fn decode_d3d12_filter(
    filter: u32,
) -> (
    vk::Filter,
    vk::Filter,
    vk::SamplerMipmapMode,
    bool,
    bool,
    vk::SamplerReductionMode,
) {
    let reduction_bits = (filter >> 7) & 3;
    let (compare_enable, reduction) = match reduction_bits {
        1 => (true, vk::SamplerReductionMode::WEIGHTED_AVERAGE),
        2 => (false, vk::SamplerReductionMode::MIN),
        3 => (false, vk::SamplerReductionMode::MAX),
        _ => (false, vk::SamplerReductionMode::WEIGHTED_AVERAGE),
    };
    let aniso = (filter & 0x40) != 0;
    let min_linear = aniso || (filter & 0x10) != 0;
    let mag_linear = aniso || (filter & 0x04) != 0;
    let mip_linear = aniso || (filter & 0x01) != 0;
    (
        if mag_linear {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        },
        if min_linear {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        },
        if mip_linear {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        },
        aniso,
        compare_enable,
        reduction,
    )
}

fn d3d12_address_mode(mode: u32) -> vk::SamplerAddressMode {
    match mode {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    }
}

fn d3d12_compare_op(func: u32) -> vk::CompareOp {
    match func {
        1 => vk::CompareOp::NEVER,
        2 => vk::CompareOp::LESS,
        3 => vk::CompareOp::EQUAL,
        4 => vk::CompareOp::LESS_OR_EQUAL,
        5 => vk::CompareOp::GREATER,
        6 => vk::CompareOp::NOT_EQUAL,
        7 => vk::CompareOp::GREATER_OR_EQUAL,
        8 => vk::CompareOp::ALWAYS,
        _ => vk::CompareOp::NEVER,
    }
}

fn classify_border_color(rgba: [f32; 4]) -> (vk::BorderColor, bool) {
    if rgba == [0.0, 0.0, 0.0, 0.0] {
        (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, false)
    } else if rgba == [0.0, 0.0, 0.0, 1.0] {
        (vk::BorderColor::FLOAT_OPAQUE_BLACK, false)
    } else if rgba == [1.0, 1.0, 1.0, 1.0] {
        (vk::BorderColor::FLOAT_OPAQUE_WHITE, false)
    } else {
        (vk::BorderColor::FLOAT_CUSTOM_EXT, true)
    }
}

fn fallback_standard_border_color(rgba: [f32; 4]) -> vk::BorderColor {
    if rgba[3] < 0.5 {
        vk::BorderColor::FLOAT_TRANSPARENT_BLACK
    } else if rgba[0] + rgba[1] + rgba[2] > 1.5 {
        vk::BorderColor::FLOAT_OPAQUE_WHITE
    } else {
        vk::BorderColor::FLOAT_OPAQUE_BLACK
    }
}

fn static_to_sampler_desc(s: &StaticSamplerDesc) -> SamplerDesc {
    let border_color = match s.border_color {
        1 => [0.0, 0.0, 0.0, 1.0],
        2 => [1.0, 1.0, 1.0, 1.0],
        _ => [0.0, 0.0, 0.0, 0.0],
    };
    SamplerDesc {
        filter: s.filter,
        address_u: s.address_u,
        address_v: s.address_v,
        address_w: s.address_w,
        mip_lod_bias: s.mip_lod_bias,
        max_anisotropy: s.max_anisotropy,
        comparison_func: s.comparison_func,
        border_color,
        min_lod: s.min_lod,
        max_lod: s.max_lod,
    }
}

fn srv_dimension_to_vk(dim: u32) -> vk::ImageViewType {
    match dim {
        2 => vk::ImageViewType::TYPE_1D,
        3 => vk::ImageViewType::TYPE_1D_ARRAY,
        4 | 6 => vk::ImageViewType::TYPE_2D,
        5 | 7 => vk::ImageViewType::TYPE_2D_ARRAY,
        8 => vk::ImageViewType::TYPE_3D,
        9 => vk::ImageViewType::CUBE,
        10 => vk::ImageViewType::CUBE_ARRAY,
        _ => vk::ImageViewType::TYPE_2D,
    }
}

fn uav_dimension_to_vk(dim: u32) -> vk::ImageViewType {
    match dim {
        2 => vk::ImageViewType::TYPE_1D,
        3 => vk::ImageViewType::TYPE_1D_ARRAY,
        4 | 6 => vk::ImageViewType::TYPE_2D,
        5 | 7 => vk::ImageViewType::TYPE_2D_ARRAY,
        8 => vk::ImageViewType::TYPE_3D,
        _ => vk::ImageViewType::TYPE_2D,
    }
}

fn resolve_uav_view_layers(
    view_type: vk::ImageViewType,
    first_array_slice: u32,
    array_size: u32,
) -> (vk::ImageViewType, u32, u32) {
    if view_type == vk::ImageViewType::TYPE_3D {
        if first_array_slice > 0 {
            let count = if array_size == u32::MAX {
                vk::REMAINING_ARRAY_LAYERS
            } else {
                array_size.max(1)
            };
            return (vk::ImageViewType::TYPE_2D_ARRAY, first_array_slice, count);
        }
        return (vk::ImageViewType::TYPE_3D, 0, 1);
    }
    let layer_count = match view_type {
        vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_2D => 1,
        _ => {
            if array_size == 0 || array_size == u32::MAX {
                vk::REMAINING_ARRAY_LAYERS
            } else {
                array_size
            }
        }
    };
    (view_type, first_array_slice, layer_count)
}

fn resolve_image_aspect(
    img_aspect: vk::ImageAspectFlags,
    vk_fmt: vk::Format,
    dxgi_fmt: DxgiFormat,
    plane_slice: u32,
) -> vk::ImageAspectFlags {
    if is_depth_dxgi(dxgi_fmt) || img_aspect.contains(vk::ImageAspectFlags::DEPTH) {
        let is_stencil_fmt = matches!(dxgi_fmt.0, 22 | 47);
        if (plane_slice == 1 || is_stencil_fmt) && img_aspect.contains(vk::ImageAspectFlags::STENCIL)
        {
            return vk::ImageAspectFlags::STENCIL;
        }
        if img_aspect.contains(vk::ImageAspectFlags::DEPTH) {
            return vk::ImageAspectFlags::DEPTH;
        }
    }
    let fmt_aspect = vk_format_aspect(vk_fmt);
    if fmt_aspect.contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
        if plane_slice == 1 {
            vk::ImageAspectFlags::STENCIL
        } else {
            vk::ImageAspectFlags::DEPTH
        }
    } else {
        fmt_aspect
    }
}

fn resolve_srv_layer_count(
    view_type: vk::ImageViewType,
    first_slice: u32,
    array_size: u32,
    img_layers: u32,
) -> u32 {
    match view_type {
        vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_3D => 1,
        vk::ImageViewType::CUBE => 6,
        vk::ImageViewType::CUBE_ARRAY => {
            if array_size == 0 || array_size == u32::MAX {
                vk::REMAINING_ARRAY_LAYERS
            } else if first_slice.saturating_add(array_size.saturating_mul(6)) <= img_layers {
                array_size * 6
            } else {
                array_size
            }
        }
        _ => {
            if array_size == 0 || array_size == u32::MAX {
                vk::REMAINING_ARRAY_LAYERS
            } else {
                array_size
            }
        }
    }
}

fn decode_component_mapping(
    mapping: ComponentMapping,
    aspect: vk::ImageAspectFlags,
) -> vk::ComponentMapping {
    let is_stencil = aspect == vk::ImageAspectFlags::STENCIL;
    if mapping.0 == 0 {
        return if is_stencil {
            vk::ComponentMapping {
                r: vk::ComponentSwizzle::ZERO,
                g: vk::ComponentSwizzle::R,
                b: vk::ComponentSwizzle::ZERO,
                a: vk::ComponentSwizzle::ONE,
            }
        } else {
            vk::ComponentMapping::default()
        };
    }
    let swz = |shift: u32| {
        let ch = (mapping.0 >> shift) & 7;
        if is_stencil {
            match ch {
                0 | 2 | 4 => vk::ComponentSwizzle::ZERO,
                1 => vk::ComponentSwizzle::R,
                3 | 5 => vk::ComponentSwizzle::ONE,
                _ => vk::ComponentSwizzle::IDENTITY,
            }
        } else {
            match ch {
                0 => vk::ComponentSwizzle::R,
                1 => vk::ComponentSwizzle::G,
                2 => vk::ComponentSwizzle::B,
                3 => vk::ComponentSwizzle::A,
                4 => vk::ComponentSwizzle::ZERO,
                5 => vk::ComponentSwizzle::ONE,
                _ => vk::ComponentSwizzle::IDENTITY,
            }
        }
    };
    vk::ComponentMapping {
        r: swz(0),
        g: swz(3),
        b: swz(6),
        a: swz(9),
    }
}

fn dxgi_format_bytes(fmt: DxgiFormat) -> u32 {
    match fmt.0 {
        1..=4 => 16,
        5..=8 => 12,
        9..=18 => 8,
        19..=22 => 8,
        23..=47 => 4,
        48..=59 => 2,
        60..=65 => 1,
        67..=69 => 4,
        85..=86 => 2,
        87..=93 => 4,
        115 => 2,
        116..=117 => 4,
        189 => 4,
        190 => 1,
        191 => 4,
        _ => 4,
    }
}

fn clamp_storage_buffer_range(range: u64, avail: u64, max_range: u64) -> u64 {
    if max_range == 0 {
        return range;
    }
    if range == vk::WHOLE_SIZE {
        if avail <= max_range {
            vk::WHOLE_SIZE
        } else {
            max_range
        }
    } else {
        range.min(max_range)
    }
}

fn requested_frame_set_count(
    frame_latency_env: Option<&str>,
    sync_mode_env: Option<&str>,
) -> u32 {
    if let Some(raw) = frame_latency_env.map(str::trim).filter(|s| !s.is_empty())
        && let Ok(lat) = raw.parse::<u32>()
    {
        return match lat {
            0 => 1,
            1 => 2,
            _ => 3,
        };
    }
    if let Some(mode) = sync_mode_env.map(str::trim).filter(|s| !s.is_empty()) {
        if mode.eq_ignore_ascii_case("present0") {
            return 1;
        }
        if mode.eq_ignore_ascii_case("present1") {
            return 2;
        }
        if mode.eq_ignore_ascii_case("ring") {
            return 3;
        }
    }
    1
}

fn total_bindings_per_set(view_slots: u32, sampler_slots: u32, accel_count: u32) -> u64 {
    4 * u64::from(view_slots)
        + u64::from(sampler_slots)
        + u64::from(accel_count)
        + u64::from(view_slots)
}

fn clamp_frame_set_count(
    requested: u32,
    bindings_per_set: u64,
    max_uab_in_all_pools: u32,
) -> u32 {
    let req = requested.max(1);
    if req == 1 || bindings_per_set == 0 {
        return 1;
    }
    let budget_sets = (u64::from(max_uab_in_all_pools) / bindings_per_set) as u32;
    req.min(budget_sets.max(1))
}

fn collect_dirty_copies(
    dirty: &mut Vec<u32>,
    dirty_mask: &mut [u8],
    src_set: vk::DescriptorSet,
    dst_set: vk::DescriptorSet,
    out: &mut Vec<vk::CopyDescriptorSet<'static>>,
) -> u64 {
    out.clear();
    if dirty.is_empty() {
        return 0;
    }
    dirty.sort_unstable();
    dirty.dedup();
    let mut run_start = [0u32; SET0_BINDING_COUNT];
    let mut run_len = [0u32; SET0_BINDING_COUNT];
    let mut open_mask = 0u8;
    let mut total_descs = 0u64;
    let push_run = |out: &mut Vec<vk::CopyDescriptorSet<'static>>,
                    total: &mut u64,
                    binding: usize,
                    start: u32,
                    len: u32| {
        out.push(
            vk::CopyDescriptorSet::default()
                .src_set(src_set)
                .src_binding(binding as u32)
                .src_array_element(start)
                .dst_set(dst_set)
                .dst_binding(binding as u32)
                .dst_array_element(start)
                .descriptor_count(len),
        );
        *total += u64::from(len);
    };
    for &elem in dirty.iter() {
        let idx = elem as usize;
        let Some(cell) = dirty_mask.get_mut(idx) else {
            continue;
        };
        let mask = *cell & ((1u8 << SET0_BINDING_COUNT) - 1);
        *cell = 0;
        let mut active = open_mask | mask;
        while active != 0 {
            let b = active.trailing_zeros() as usize;
            active &= active - 1;
            let bit = 1u8 << b;
            let has_cur = (mask & bit) != 0;
            let is_open = (open_mask & bit) != 0;
            if is_open && has_cur && run_start[b].checked_add(run_len[b]) == Some(elem) {
                run_len[b] += 1;
            } else {
                if is_open {
                    push_run(out, &mut total_descs, b, run_start[b], run_len[b]);
                    open_mask &= !bit;
                }
                if has_cur {
                    run_start[b] = elem;
                    run_len[b] = 1;
                    open_mask |= bit;
                }
            }
        }
    }
    while open_mask != 0 {
        let b = open_mask.trailing_zeros() as usize;
        open_mask &= open_mask - 1;
        push_run(out, &mut total_descs, b, run_start[b], run_len[b]);
    }
    dirty.clear();
    total_descs
}

pub fn resolve_cbv_range(
    offset: u64,
    max_range: u64,
    size_in_bytes: u32,
    min_align: u64,
) -> (u64, u64) {
    let align = min_align.max(1);
    let aligned_offset = (offset / align) * align;
    let delta = offset - aligned_offset;
    let avail = max_range.saturating_add(delta);
    let range = (size_in_bytes as u64).saturating_add(delta).min(avail);
    (aligned_offset, range)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_cbv_range_preserves_16_byte_aligned_offsets() {
        assert_eq!(resolve_cbv_range(16, 512 - 16, 64, 16), (16, 64));
        assert_eq!(resolve_cbv_range(48, 512 - 48, 128, 16), (48, 128));
        assert_eq!(resolve_cbv_range(496, 16, 64, 16), (496, 16));
        assert_eq!(resolve_cbv_range(24, 512 - 24, 32, 16), (16, 40));
        assert_eq!(resolve_cbv_range(48, 512 - 48, 64, 0), (48, 64));
    }

    #[test]
    fn stencil_srv_component_mapping_swizzles_g_from_r() {
        let default_stencil =
            decode_component_mapping(ComponentMapping(0), vk::ImageAspectFlags::STENCIL);
        assert_eq!(default_stencil.r, vk::ComponentSwizzle::ZERO);
        assert_eq!(default_stencil.g, vk::ComponentSwizzle::R);
        assert_eq!(default_stencil.b, vk::ComponentSwizzle::ZERO);
        assert_eq!(default_stencil.a, vk::ComponentSwizzle::ONE);

        let identity_stencil =
            decode_component_mapping(ComponentMapping(0x1688), vk::ImageAspectFlags::STENCIL);
        assert_eq!(identity_stencil.r, vk::ComponentSwizzle::ZERO);
        assert_eq!(identity_stencil.g, vk::ComponentSwizzle::R);
        assert_eq!(identity_stencil.b, vk::ComponentSwizzle::ZERO);
        assert_eq!(identity_stencil.a, vk::ComponentSwizzle::ONE);

        let gggg = ComponentMapping(1 | (1 << 3) | (1 << 6) | (1 << 9) | (1 << 12));
        let gggg_stencil = decode_component_mapping(gggg, vk::ImageAspectFlags::STENCIL);
        assert_eq!(gggg_stencil.r, vk::ComponentSwizzle::R);
        assert_eq!(gggg_stencil.g, vk::ComponentSwizzle::R);
        assert_eq!(gggg_stencil.b, vk::ComponentSwizzle::R);
        assert_eq!(gggg_stencil.a, vk::ComponentSwizzle::R);

        let default_color =
            decode_component_mapping(ComponentMapping(0), vk::ImageAspectFlags::COLOR);
        assert_eq!(default_color.r, vk::ComponentSwizzle::IDENTITY);
        assert_eq!(default_color.g, vk::ComponentSwizzle::IDENTITY);
        assert_eq!(default_color.b, vk::ComponentSwizzle::IDENTITY);
        assert_eq!(default_color.a, vk::ComponentSwizzle::IDENTITY);

        let identity_depth =
            decode_component_mapping(ComponentMapping(0x1688), vk::ImageAspectFlags::DEPTH);
        assert_eq!(identity_depth.r, vk::ComponentSwizzle::R);
        assert_eq!(identity_depth.g, vk::ComponentSwizzle::G);
        assert_eq!(identity_depth.b, vk::ComponentSwizzle::B);
        assert_eq!(identity_depth.a, vk::ComponentSwizzle::A);

        let gggg_color = decode_component_mapping(gggg, vk::ImageAspectFlags::COLOR);
        assert_eq!(gggg_color.r, vk::ComponentSwizzle::G);
        assert_eq!(gggg_color.g, vk::ComponentSwizzle::G);
        assert_eq!(gggg_color.b, vk::ComponentSwizzle::G);
        assert_eq!(gggg_color.a, vk::ComponentSwizzle::G);
    }

    #[test]
    fn resolve_uav_view_layers_switches_tex3d_with_first_w_slice_to_2d_array() {
        assert_eq!(
            resolve_uav_view_layers(vk::ImageViewType::TYPE_3D, 0, 4),
            (vk::ImageViewType::TYPE_3D, 0, 1)
        );
        assert_eq!(
            resolve_uav_view_layers(vk::ImageViewType::TYPE_3D, 2, 4),
            (vk::ImageViewType::TYPE_2D_ARRAY, 2, 4)
        );
        assert_eq!(
            resolve_uav_view_layers(vk::ImageViewType::TYPE_3D, 3, 0),
            (vk::ImageViewType::TYPE_2D_ARRAY, 3, 1)
        );
        assert_eq!(
            resolve_uav_view_layers(vk::ImageViewType::TYPE_3D, 1, u32::MAX),
            (vk::ImageViewType::TYPE_2D_ARRAY, 1, vk::REMAINING_ARRAY_LAYERS)
        );
        assert_eq!(
            resolve_uav_view_layers(vk::ImageViewType::TYPE_2D_ARRAY, 2, 0),
            (vk::ImageViewType::TYPE_2D_ARRAY, 2, vk::REMAINING_ARRAY_LAYERS)
        );
    }

    #[test]
    fn frame_set_count_respects_env_and_pool_budget() {
        assert_eq!(requested_frame_set_count(None, None), 1);
        assert_eq!(requested_frame_set_count(Some("0"), None), 1);
        assert_eq!(requested_frame_set_count(Some("1"), None), 2);
        assert_eq!(requested_frame_set_count(Some("2"), None), 3);
        assert_eq!(requested_frame_set_count(Some("5"), None), 3);
        assert_eq!(requested_frame_set_count(Some("0"), Some("ring")), 1);
        assert_eq!(requested_frame_set_count(None, Some("present0")), 1);
        assert_eq!(requested_frame_set_count(None, Some("present1")), 2);
        assert_eq!(requested_frame_set_count(None, Some("ring")), 3);
        assert_eq!(requested_frame_set_count(Some(""), Some("present0")), 1);

        let per_set_rt = total_bindings_per_set(100_000, 2048, 100_000);
        assert_eq!(per_set_rt, 602_048);
        let per_set_no_rt = total_bindings_per_set(100_000, 2048, 1);
        assert_eq!(per_set_no_rt, 502_049);

        assert_eq!(clamp_frame_set_count(3, 400_000, 1_500_000), 3);
        assert_eq!(clamp_frame_set_count(3, 400_000, 1_000_000), 2);
        assert_eq!(clamp_frame_set_count(3, 600_000, 1_000_000), 1);
        assert_eq!(clamp_frame_set_count(2, 500_000, 1_000_000), 2);
        assert_eq!(clamp_frame_set_count(2, 500_001, 1_000_000), 1);
        assert_eq!(clamp_frame_set_count(2, 1_200_000, 1_000_000), 1);
        assert_eq!(clamp_frame_set_count(1, 500_000, 100), 1);
        assert_eq!(clamp_frame_set_count(3, 500_000, 0), 1);
    }

    #[test]
    fn dirty_mask_coalesces_contiguous_runs_per_binding() {
        let src = vk::DescriptorSet::from_raw(0x11);
        let dst = vk::DescriptorSet::from_raw(0x22);
        let mut mask = vec![0u8; 32];
        mask[5] = (1 << 0) | (1 << 2);
        mask[6] = 1 << 0;
        mask[7] = (1 << 0) | (1 << 2);
        mask[10] = (1 << 0) | (1 << 4) | (1 << 6);
        mask[11] = (1 << 0) | (1 << 6);
        mask[12] = 1 << 0;

        let mut dirty = vec![12, 5, 7, 6, 10, 5, 11];
        let mut copies = Vec::new();
        let total = collect_dirty_copies(&mut dirty, &mut mask, src, dst, &mut copies);

        assert_eq!(total, 11);
        assert!(dirty.is_empty());
        assert!(mask.iter().all(|&b| b == 0));

        let mut got: Vec<(u32, u32, u32)> = copies
            .iter()
            .map(|c| {
                assert_eq!(c.src_set, src);
                assert_eq!(c.dst_set, dst);
                assert_eq!(c.src_binding, c.dst_binding);
                assert_eq!(c.src_array_element, c.dst_array_element);
                (c.src_binding, c.src_array_element, c.descriptor_count)
            })
            .collect();
        got.sort_unstable();
        assert_eq!(
            got,
            vec![
                (0, 5, 3),
                (0, 10, 3),
                (2, 5, 1),
                (2, 7, 1),
                (4, 10, 1),
                (6, 10, 2),
            ]
        );

        let zero = collect_dirty_copies(&mut dirty, &mut mask, src, dst, &mut copies);
        assert_eq!(zero, 0);
        assert!(copies.is_empty());
    }

    #[test]
    fn frame_sets_mark_dirty_tracks_other_sets_without_duplicates() {
        let make = |raw: u64| FrameSet {
            set: vk::DescriptorSet::from_raw(raw),
            open_lists: 0,
            pending: Vec::new(),
            dirty_mask: vec![0u8; 16].into_boxed_slice(),
            dirty: Vec::new(),
        };
        let mut fs = FrameSets {
            current: 0,
            entries: vec![make(1), make(2), make(3)],
            scratch_copies: Vec::new(),
            writes: 0,
            replayed: 0,
            flip_waits: 0,
            flip_skips: 0,
        };
        fs.mark_dirty_others(0, BIND_SAMPLED_IMAGE, 4, 2);
        fs.mark_dirty_others(0, BIND_STORAGE_BUFFER, 4, 1);
        fs.mark_dirty_others(0, BIND_SAMPLED_IMAGE, 4, 1);

        assert!(fs.entries[0].dirty.is_empty());
        assert_eq!(fs.entries[1].dirty, vec![4, 5]);
        assert_eq!(fs.entries[2].dirty, vec![4, 5]);
        assert_eq!(
            fs.entries[1].dirty_mask[4],
            (1 << BIND_SAMPLED_IMAGE) | (1 << BIND_STORAGE_BUFFER)
        );
        assert_eq!(fs.entries[1].dirty_mask[5], 1 << BIND_SAMPLED_IMAGE);
    }

    #[test]
    fn slot_masks_atomic_load_store_and_concurrent_disjoint_updates() {
        let slots = Arc::new(SlotMasks::new(64));
        assert_eq!(slots.load(0), SlotMask::EMPTY);
        assert_eq!(slots.load(999), SlotMask::EMPTY);
        slots.store(999, SlotMask::SAMPLER);
        assert_eq!(slots.load(999), SlotMask::EMPTY);

        let combo = SlotMask::STORAGE_BUFFER | SlotMask::UNIFORM_TEXEL | SlotMask::TLAS;
        slots.store(7, combo);
        assert_eq!(slots.load(7), combo);
        slots.store(7, SlotMask::EMPTY);
        assert_eq!(slots.load(7), SlotMask::EMPTY);

        let mut threads = Vec::new();
        for t in 0..8usize {
            let slots = Arc::clone(&slots);
            threads.push(std::thread::spawn(move || {
                let mask = match t % 4 {
                    0 => SlotMask::SAMPLED_IMAGE,
                    1 => SlotMask::STORAGE_IMAGE | SlotMask::SAMPLED_IMAGE,
                    2 => SlotMask::STORAGE_BUFFER,
                    _ => SlotMask::STORAGE_TEXEL | SlotMask::UNIFORM_TEXEL,
                };
                for iter in 0..200u32 {
                    for off in 0..8usize {
                        let idx = t * 8 + off;
                        slots.store(idx, if iter % 2 == 0 { SlotMask::EMPTY } else { mask });
                    }
                }
                mask
            }));
        }
        for (t, h) in threads.into_iter().enumerate() {
            let expected = h.join().unwrap();
            for off in 0..8usize {
                assert_eq!(slots.load(t * 8 + off), expected);
            }
        }
    }

    #[test]
    fn stripe_mask_orders_dedups_overlaps_wraps_and_locks_without_deadlock() {
        let collect = |m: StripeMask| {
            let mut out = Vec::new();
            m.for_each_ascending(|i| out.push(i));
            out
        };

        let mut empty = StripeMask::default();
        empty.insert_range(10, 0);
        assert!(empty.is_empty());
        assert_eq!(empty.single_stripe(), None);
        assert!(collect(empty).is_empty());

        let mut single = StripeMask::default();
        single.insert_range(263, 1);
        assert_eq!(single.single_stripe(), Some(7));
        assert_eq!(collect(single), vec![7]);

        let mut unsorted = StripeMask::default();
        unsorted.insert_range(256 + 7, 1);
        unsorted.insert_range(7, 1);
        unsorted.insert_range(3, 1);
        unsorted.insert_range(130, 1);
        unsorted.insert_range(127, 1);
        unsorted.insert_range(0, 1);
        assert_eq!(unsorted.single_stripe(), None);
        assert_eq!(collect(unsorted), vec![0, 2, 3, 7, 127]);

        let mut overlap = StripeMask::default();
        overlap.insert_range(12, 6);
        overlap.insert_range(10, 5);
        assert_eq!(collect(overlap), vec![10, 11, 12, 13, 14, 15, 16, 17]);

        let mut wrapped = StripeMask::default();
        wrapped.insert_range(126, 4);
        assert_eq!(collect(wrapped), vec![0, 1, 126, 127]);

        let mut full = StripeMask::default();
        full.insert_range(50, 128);
        assert_eq!(collect(full), (0..128).collect::<Vec<_>>());

        let stripes = Arc::new(make_slot_stripes());
        let counter = Arc::new(AtomicU32::new(0));
        let mut threads = Vec::new();
        for t in 0..8u32 {
            let stripes = Arc::clone(&stripes);
            let counter = Arc::clone(&counter);
            threads.push(std::thread::spawn(move || {
                for step in 0..250u32 {
                    let mut m = StripeMask::default();
                    m.insert_range((t * 37 + step * 13) % 512, 3);
                    m.insert_range((127u32.wrapping_sub(t * 11 + step * 7)) % 512, 4);
                    with_slot_stripes(&stripes, m, || {
                        counter.fetch_add(1, Ordering::Relaxed);
                    });
                }
            }));
        }
        for h in threads {
            h.join().unwrap();
        }
        assert_eq!(counter.load(Ordering::Relaxed), 8 * 250);
    }

    #[test]
    fn unified_set0_lock_keeps_descriptor_and_slot_mask_atomic() {
        assert!(!copy_range_has_tlas(false, 8, 0, 1));
        assert!(copy_range_has_tlas(true, 8, 7, 20));
        assert!(copy_range_has_tlas(true, 8, 20, 7));
        assert!(!copy_range_has_tlas(true, 8, 8, 20));

        for tlas_needs_serial in [false, true] {
            let slot_count = 32usize;
            let tlas_slots = 8u32;
            let vk_slots = Arc::new(SlotMasks::new(slot_count));
            let heap_slots = Arc::new(SlotMasks::new(slot_count));
            let stripes = Arc::new(make_slot_stripes());
            let tlas_gate = Arc::new(RwLock::new(()));
            let non_tlas_active = Arc::new(AtomicU32::new(0));
            let tlas_active = Arc::new(AtomicU32::new(0));

            let mut threads = Vec::new();
            for t in 0..4u32 {
                let vk_slots = Arc::clone(&vk_slots);
                let heap_slots = Arc::clone(&heap_slots);
                let stripes = Arc::clone(&stripes);
                let tlas_gate = Arc::clone(&tlas_gate);
                let non_tlas_active = Arc::clone(&non_tlas_active);
                let tlas_active = Arc::clone(&tlas_active);
                threads.push(std::thread::spawn(move || {
                    for step in 0..250u32 {
                        let slot = (t * 7 + step * 3) % (slot_count as u32);
                        let (mask, has_tlas) = match (t + step) % 5 {
                            0 => (SlotMask::SAMPLED_IMAGE, false),
                            1 => (SlotMask::STORAGE_BUFFER | SlotMask::UNIFORM_TEXEL, false),
                            2 => (SlotMask::STORAGE_IMAGE | SlotMask::SAMPLED_IMAGE, false),
                            3 if slot < tlas_slots => (SlotMask::TLAS, true),
                            _ => (SlotMask::EMPTY, false),
                        };
                        let mut sm = StripeMask::default();
                        sm.insert_range(slot, 1);
                        with_striped_tlas_lock(
                            tlas_needs_serial,
                            &tlas_gate,
                            &stripes,
                            sm,
                            has_tlas,
                            || {
                                if tlas_needs_serial {
                                    if has_tlas {
                                        assert_eq!(non_tlas_active.load(Ordering::Acquire), 0);
                                        assert_eq!(tlas_active.fetch_add(1, Ordering::AcqRel), 0);
                                    } else {
                                        assert_eq!(tlas_active.load(Ordering::Acquire), 0);
                                        non_tlas_active.fetch_add(1, Ordering::AcqRel);
                                    }
                                }
                                if !mask.is_empty() {
                                    vk_slots.store(slot as usize, mask);
                                }
                                heap_slots.store(slot as usize, mask);
                                if tlas_needs_serial {
                                    if has_tlas {
                                        tlas_active.fetch_sub(1, Ordering::AcqRel);
                                    } else {
                                        non_tlas_active.fetch_sub(1, Ordering::AcqRel);
                                    }
                                }
                            },
                        );
                    }
                }));
            }
            for t in 0..4u32 {
                let vk_slots = Arc::clone(&vk_slots);
                let heap_slots = Arc::clone(&heap_slots);
                let stripes = Arc::clone(&stripes);
                let tlas_gate = Arc::clone(&tlas_gate);
                let non_tlas_active = Arc::clone(&non_tlas_active);
                let tlas_active = Arc::clone(&tlas_active);
                threads.push(std::thread::spawn(move || {
                    for step in 0..250u32 {
                        let count = 1 + (step % 4);
                        let limit = (slot_count as u32) - count;
                        let src = (t * 5 + step * 11) % (limit + 1);
                        let dst = limit - ((t * 3 + step * 7) % (limit + 1));
                        let mut sm = StripeMask::default();
                        sm.insert_range(src, count);
                        sm.insert_range(dst, count);
                        let has_tlas = copy_range_has_tlas(tlas_needs_serial, tlas_slots, src, dst);
                        with_striped_tlas_lock(
                            tlas_needs_serial,
                            &tlas_gate,
                            &stripes,
                            sm,
                            has_tlas,
                            || {
                                if tlas_needs_serial {
                                    if has_tlas {
                                        assert_eq!(non_tlas_active.load(Ordering::Acquire), 0);
                                        assert_eq!(tlas_active.fetch_add(1, Ordering::AcqRel), 0);
                                    } else {
                                        assert_eq!(tlas_active.load(Ordering::Acquire), 0);
                                        non_tlas_active.fetch_add(1, Ordering::AcqRel);
                                    }
                                }
                                let mut snap = [SlotMask::EMPTY; 4];
                                for i in 0..count as usize {
                                    let m = heap_slots.load(src as usize + i);
                                    let vk_m = vk_slots.load(src as usize + i);
                                    assert!(
                                        vk_m.contains(m),
                                        "stale src mask {m:?} not in vk {vk_m:?}"
                                    );
                                    snap[i] = m;
                                }
                                let reverse = dst > src;
                                for step_i in 0..count as usize {
                                    let i = if reverse {
                                        count as usize - 1 - step_i
                                    } else {
                                        step_i
                                    };
                                    let m = snap[i];
                                    let s_idx = src as usize + i;
                                    let d_idx = dst as usize + i;
                                    if !m.is_empty() && s_idx != d_idx {
                                        vk_slots.store(d_idx, m);
                                    }
                                }
                                for (i, &m) in snap[..count as usize].iter().enumerate() {
                                    heap_slots.store(dst as usize + i, m);
                                }
                                if tlas_needs_serial {
                                    if has_tlas {
                                        tlas_active.fetch_sub(1, Ordering::AcqRel);
                                    } else {
                                        non_tlas_active.fetch_sub(1, Ordering::AcqRel);
                                    }
                                }
                            },
                        );
                    }
                }));
            }
            for h in threads {
                h.join().unwrap();
            }
            for i in 0..slot_count {
                let m = heap_slots.load(i);
                let vk_m = vk_slots.load(i);
                assert!(
                    vk_m.contains(m),
                    "slot {i} heap {m:?} missing from vk {vk_m:?}"
                );
            }
        }
    }
}

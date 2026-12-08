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

mod copies;
mod descbuf;
mod geometry;
mod helpers;
mod layouts;
mod nulls;
mod raw;
mod setup;
mod writes;
#[cfg(test)]
mod descbuf_tests;
#[cfg(test)]
mod layout_tests;
#[cfg(test)]
mod tests;

use helpers::*;
pub use helpers::resolve_cbv_range;
use descbuf::DescBufSet0;
use raw::{Set0Copy, Set0Src, Set0Write, apply_classic};

#[derive(Clone, Copy, Debug)]
pub struct StaticSamplerSet {
    pub layout: vk::DescriptorSetLayout,
    pub set: vk::DescriptorSet,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Set0Bind {
    #[default]
    Unbound,
    Set(vk::DescriptorSet),
    Region(u8),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SamplerSetBind {
    Set(vk::DescriptorSet),
    Embedded,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DescBufferBinding {
    pub address: vk::DeviceAddress,
    pub usage: vk::BufferUsageFlags,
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

// Writes, then copies (vkUpdateDescriptorSets order), into one classic set or one descriptor-buffer region.
fn write_set0(
    device: &VkDevice,
    descbuf: Option<&DescBufSet0>,
    bind: Set0Bind,
    writes: &[Set0Write],
    copies: &[Set0Copy],
) {
    match (descbuf, bind) {
        (Some(db), Set0Bind::Region(region)) => {
            let region = u32::from(region);
            for w in writes {
                db.encode(device, w, region);
            }
            for c in copies {
                db.copy(c, region);
            }
        }
        (None, Set0Bind::Set(set)) => apply_classic(device, set, writes, copies),
        (db, bind) => unreachable!(
            "set0 target {bind:?} does not match descriptor-buffer mode {}",
            db.is_some()
        ),
    }
}

enum Set0Target<'a> {
    Direct(&'a AtomicU64),
    Buffered(&'a mut FrameSets),
}

struct Set0UpdateCtx<'a> {
    device: &'a VkDevice,
    descbuf: Option<&'a DescBufSet0>,
    binds: &'a [Set0Bind],
    target: Set0Target<'a>,
}

impl Set0UpdateCtx<'_> {
    fn apply(&mut self, writes: &[Set0Write], copies: &[Set0Copy]) {
        if writes.is_empty() && copies.is_empty() {
            return;
        }
        match &mut self.target {
            Set0Target::Direct(direct_writes) => {
                let touched = writes.len() as u64
                    + copies.iter().map(|c| u64::from(c.count)).sum::<u64>();
                write_set0(self.device, self.descbuf, self.binds[0], writes, copies);
                direct_writes.fetch_add(touched, Ordering::Relaxed);
            }
            Set0Target::Buffered(state) => {
                let cur_idx = state.current;
                let cur = self.binds[cur_idx];
                write_set0(self.device, self.descbuf, cur, writes, copies);
                let mut touched = 0u64;
                for w in writes {
                    touched += 1;
                    state.mark_dirty_others(cur_idx, w.binding, w.elem, 1);
                }
                for c in copies {
                    touched += u64::from(c.count);
                    state.mark_dirty_others(cur_idx, c.binding, c.dst_elem, c.count);
                }
                state.writes += touched;
            }
        }
    }
}

enum NullWriteTarget {
    Init(Set0Bind),
    HeapSlot(DescHeapHandle, SlotMask),
}

struct FrameSet {
    open_lists: u32,
    pending: Vec<(FenceHandle, u64)>,
    dirty_mask: Box<[u8]>,
    dirty: Vec<u32>,
}

struct FrameSets {
    current: usize,
    entries: Vec<FrameSet>,
    scratch_runs: Vec<(u32, u32, u32)>,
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
    buffer_va: u64,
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
    set0_binds: Box<[Set0Bind]>,
    descbuf: Option<DescBufSet0>,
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
    tlas_by_va: RwLock<HashMap<u64, (vk::AccelerationStructureKHR, u64)>>,
}

impl DescriptorManager {
    pub fn uses_descriptor_buffer(&self) -> bool {
        self.device.uses_descriptor_buffer()
    }

    pub fn descriptor_buffer_binding(&self) -> Option<DescBufferBinding> {
        self.descbuf.as_ref().map(DescBufSet0::binding)
    }

    pub fn region_offset(&self, idx: u8) -> u64 {
        self.descbuf
            .as_ref()
            .map_or(0, |db| db.geom().region_offset(u32::from(idx)))
    }

    fn tlas_lookup(&self, va: u64) -> Option<(vk::AccelerationStructureKHR, u64)> {
        self.tlas_by_va.read().unwrap().get(&va).copied()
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
            if let Some(db) = self.descbuf.as_mut() {
                db.destroy(&self.device);
            }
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

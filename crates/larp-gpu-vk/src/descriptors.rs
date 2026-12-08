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
    MAX_VIEW_SLOTS_PORTABLE, MemoryKind, MemoryPool, PUSH_CONSTANTS_SIZE, QueueKind, ResourceDesc,
    SampleDesc, SamplerDesc, StaticSamplerDesc,
};

use super::device::VkDevice;
use super::resource::{ResourceStore, dxgi_to_vk_format, is_depth_dxgi, vk_format_aspect};

pub(crate) mod chunks;
mod copies;
mod descbuf;
mod dirty;
mod geometry;
mod helpers;
mod layouts;
mod nulls;
mod raw;
mod ring;
mod setup;
pub(crate) mod staging;
pub(crate) mod upload;
mod writes;
#[cfg(test)]
mod chunks_tests;
#[cfg(test)]
mod descbuf_tests;
#[cfg(test)]
mod dirty_tests;
#[cfg(test)]
mod layout_tests;
#[cfg(test)]
mod ring_tests;
#[cfg(test)]
mod staging_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod upload_tests;

pub use upload::Set0UploadStats;

use helpers::*;
pub use helpers::resolve_cbv_range;
use descbuf::{DescBufSet0, EncodedWrite};
use raw::{Set0Copy, Set0Src, Set0Write, apply_classic};
use ring::FrameRing;
use upload::Set0Uploader;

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
struct StripeLock {
    lock: Mutex<()>,
    requested: AtomicU64,
    written: AtomicU64,
    elided: AtomicU64,
}

impl StripeLock {
    fn new() -> Self {
        Self {
            lock: Mutex::new(()),
            requested: AtomicU64::new(0),
            written: AtomicU64::new(0),
            elided: AtomicU64::new(0),
        }
    }

    #[inline]
    fn record(&self, requested: u64, written: u64) {
        if requested == 0 {
            return;
        }
        debug_assert!(written <= requested);
        self.requested.fetch_add(requested, Ordering::Relaxed);
        if written != 0 {
            self.written.fetch_add(written, Ordering::Relaxed);
        }
        if written != requested {
            self.elided.fetch_add(requested - written, Ordering::Relaxed);
        }
    }
}

fn stripe_totals(stripes: &[StripeLock]) -> (u64, u64, u64) {
    stripes.iter().fold((0, 0, 0), |(r, w, e), s| {
        (
            r + s.requested.load(Ordering::Relaxed),
            w + s.written.load(Ordering::Relaxed),
            e + s.elided.load(Ordering::Relaxed),
        )
    })
}

fn make_slot_stripes() -> Box<[StripeLock; SLOT_STRIPE_COUNT]> {
    let stripes: Vec<StripeLock> = (0..SLOT_STRIPE_COUNT).map(|_| StripeLock::new()).collect();
    stripes
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct StripeMask(u128);

impl StripeMask {
    const ALL: Self = Self(u128::MAX);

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

    #[cfg(test)]
    fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    fn lowest(self) -> Option<usize> {
        (self.0 != 0).then(|| self.0.trailing_zeros() as usize)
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
        let _guard = stripes[idx].lock.lock().unwrap_or_else(|e| e.into_inner());
        return f();
    }
    let mut guards: [Option<MutexGuard<'_, ()>>; SLOT_STRIPE_COUNT] =
        [const { None }; SLOT_STRIPE_COUNT];
    let mut len = 0usize;
    mask.for_each_ascending(|idx| {
        guards[len] = Some(stripes[idx].lock.lock().unwrap_or_else(|e| e.into_inner()));
        len += 1;
    });
    let out = f();
    drop(guards);
    out
}

// Excludes every shadow writer: all stripes are taken in ascending order, like any partial stripe set.
fn with_all_slot_stripes<R>(stripes: &[StripeLock; SLOT_STRIPE_COUNT], f: impl FnOnce() -> R) -> R {
    with_slot_stripes(stripes, StripeMask::ALL, f)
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

// Classic frame-ring dirty marking plus the hot counters of the lowest locked stripe.
struct Set0Sink<'a> {
    ring: Option<(&'a FrameRing, usize)>,
    counters: &'a StripeLock,
}

impl Set0Sink<'_> {
    #[inline]
    fn mark(&self, binding: u32, start: u32, count: u32) {
        if let Some((ring, cur)) = self.ring {
            ring.mark_others(cur, binding, start, count);
        }
    }

    fn commit_encoded(&self, db: &DescBufSet0, writes: &[EncodedWrite]) {
        let written = writes.iter().filter(|w| db.commit(w)).count() as u64;
        self.counters.record(writes.len() as u64, written);
    }

    fn copy_encoded(&self, db: &DescBufSet0, copies: &[Set0Copy]) {
        let mut requested = 0u64;
        let mut written = 0u64;
        for c in copies {
            requested += u64::from(c.count);
            if db.copy_checked(c) {
                written += u64::from(c.count);
            }
        }
        self.counters.record(requested, written);
    }

    fn note_classic(&self, writes: &[Set0Write], copies: &[Set0Copy]) {
        let mut touched = 0u64;
        for w in writes {
            touched += 1;
            self.mark(w.binding, w.elem, 1);
        }
        for c in copies {
            touched += u64::from(c.count);
            self.mark(c.binding, c.dst_elem, c.count);
        }
        self.counters.record(touched, touched);
    }
}

#[derive(Clone, Copy)]
enum Set0Writes<'a> {
    Classic(&'a [Set0Write]),
    Encoded(&'a [EncodedWrite]),
}

struct Set0UpdateCtx<'a> {
    device: &'a VkDevice,
    descbuf: Option<&'a DescBufSet0>,
    bind: Set0Bind,
    sink: Set0Sink<'a>,
}

impl Set0UpdateCtx<'_> {
    fn write(&self, writes: Set0Writes<'_>) {
        match (self.descbuf, self.bind, writes) {
            (_, _, Set0Writes::Classic([]) | Set0Writes::Encoded([])) => {}
            (Some(db), Set0Bind::Region(0), Set0Writes::Encoded(ews)) => {
                self.sink.commit_encoded(db, ews);
            }
            (None, Set0Bind::Set(set), Set0Writes::Classic(ws)) => {
                apply_classic(self.device, set, ws, &[]);
                self.sink.note_classic(ws, &[]);
            }
            (db, bind, _) => unreachable!(
                "set0 write into {bind:?} does not match descriptor-buffer mode {}",
                db.is_some()
            ),
        }
    }

    fn copy(&self, copies: &[Set0Copy]) {
        if copies.is_empty() {
            return;
        }
        match (self.descbuf, self.bind) {
            (Some(db), Set0Bind::Region(0)) => {
                self.sink.copy_encoded(db, copies);
            }
            (None, Set0Bind::Set(set)) => {
                apply_classic(self.device, set, &[], copies);
                self.sink.note_classic(&[], copies);
            }
            (db, bind) => unreachable!(
                "set0 copy into {bind:?} does not match descriptor-buffer mode {}",
                db.is_some()
            ),
        }
    }
}

enum NullWriteTarget {
    Init(Set0Bind),
    HeapSlot(DescHeapHandle, SlotMask),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) struct Set0Telemetry {
    pub requested: u64,
    pub written: u64,
    pub elided: u64,
    pub replayed: u64,
    pub replayed_bytes: u64,
    pub replay_bursts: u64,
    pub flip_waits: u64,
    pub flip_skips: u64,
    pub sampler_hits: u64,
    pub sampler_misses: u64,
    pub image_view_hits: u64,
    pub image_view_misses: u64,
}

impl Set0Telemetry {
    fn gather(stripes: &[StripeLock], ring: &FrameRing, cache: (u64, u64, u64, u64)) -> Self {
        let (requested, written, elided) = stripe_totals(stripes);
        let (sampler_hits, sampler_misses, image_view_hits, image_view_misses) = cache;
        Self {
            requested,
            written,
            elided,
            replayed: ring.replayed(),
            replayed_bytes: ring.replayed_bytes(),
            replay_bursts: ring.replay_bursts(),
            flip_waits: ring.flip_waits(),
            flip_skips: ring.flip_skips(),
            sampler_hits,
            sampler_misses,
            image_view_hits,
            image_view_misses,
        }
    }

    fn frame_stats(&self) -> (u64, u64, u64, u64) {
        (
            self.requested,
            self.replayed,
            self.flip_waits,
            self.flip_skips,
        )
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
    set0_uploader: Option<Set0Uploader>,
    host_frames: u32,
    sync_waits: AtomicU64,
    sync_replay_calls: AtomicU64,
    sync_hazards: AtomicU64,
    ring: RwLock<FrameRing>,
    slot_stripes: Box<[StripeLock; SLOT_STRIPE_COUNT]>,
    tlas_needs_serial: bool,
    tlas_gate: RwLock<()>,
    empty_set_layout: vk::DescriptorSetLayout,
    view_slots: u32,
    tlas_slots: u32,
    sampler_slots: u32,
    warn_budget: AtomicU32,
    samplers: RwLock<HashMap<SamplerKey, vk::Sampler>>,
    static_sampler_sets: RwLock<HashMap<(u32, Vec<(u32, SamplerKey)>), StaticSamplerSet>>,
    static_sampler_pools: Mutex<Vec<vk::DescriptorPool>>,
    pipeline_layouts: RwLock<HashMap<(u64, u64), vk::PipelineLayout>>,
    heaps: RwLock<HashMap<DescHeapHandle, Arc<DescHeapEntry>>>,
    next_heap_id: AtomicU32,
    tlas_by_va: RwLock<HashMap<u64, (vk::AccelerationStructureKHR, u64)>>,
}

impl DescriptorManager {
    pub(crate) fn with_all_stripes<R>(&self, f: impl FnOnce() -> R) -> R {
        with_all_slot_stripes(&self.slot_stripes, f)
    }

    // Records the dirty set0 chunks into an upload that the caller must submit ahead of `queue`'s work.
    pub(crate) fn begin_set0_upload(
        &self,
        queue: QueueKind,
    ) -> BackendResult<Option<upload::Set0Upload<'_>>> {
        let (Some(db), Some(uploader)) = (self.descbuf.as_ref(), self.set0_uploader.as_ref())
        else {
            return Ok(None);
        };
        let on_graphics =
            std::ptr::eq(self.device.queue(queue), self.device.queue(QueueKind::Graphics));
        debug_assert!(on_graphics, "set0 upload requested on {queue:?}, not the graphics VkQueue");
        if !on_graphics {
            return Err(BackendError::InvalidArgument(format!(
                "set0 upload must run on the graphics VkQueue, got {queue:?}"
            )));
        }
        uploader.begin(
            &self.device,
            db.buffer(),
            db.dirty(),
            |stage| self.with_all_stripes(stage),
            |runs, dst| db.stage_runs(runs, dst),
        )
    }

    pub(crate) fn set0_upload_stats(&self) -> Set0UploadStats {
        self.set0_uploader
            .as_ref()
            .map_or_else(Set0UploadStats::default, Set0Uploader::stats)
    }

    pub fn uses_descriptor_buffer(&self) -> bool {
        self.device.uses_descriptor_buffer()
    }

    pub fn descriptor_buffer_binding(&self) -> Option<DescBufferBinding> {
        self.descbuf.as_ref().map(DescBufSet0::binding)
    }

    pub fn region_offset(&self, idx: u8) -> u64 {
        self.descbuf
            .as_ref()
            .map_or(0, |db| db.region_offset(usize::from(idx)))
    }

    fn tlas_lookup(&self, va: u64) -> Option<(vk::AccelerationStructureKHR, u64)> {
        self.tlas_by_va.read().unwrap().get(&va).copied()
    }

    pub(crate) fn live_va_hit(&self, va: u64) -> Option<crate::diag::LiveHit> {
        if let Some((handle, base, size)) = self.descbuf.as_ref().and_then(DescBufSet0::va_span)
            && va >= base
            && va - base < size
        {
            return Some(crate::diag::LiveHit {
                kind: crate::diag::VaKind::DescriptorBuffer,
                handle,
                base,
                size,
                label: "desc_buf_set0",
            });
        }
        let map = self.tlas_by_va.try_read().ok()?;
        map.iter().find_map(|(&gpu_va, &(accel, addr))| {
            let base = if gpu_va == va {
                gpu_va
            } else if addr != 0 && addr == va {
                addr
            } else {
                return None;
            };
            Some(crate::diag::LiveHit {
                kind: crate::diag::VaKind::Tlas,
                handle: accel.as_raw(),
                base,
                size: 1,
                label: "tlas",
            })
        })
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
            if let Some(uploader) = self.set0_uploader.as_mut() {
                uploader.destroy(&self.device);
            }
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

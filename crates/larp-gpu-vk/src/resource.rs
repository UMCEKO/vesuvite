use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use ash::vk;
use larp_gpu_abi::{
    BackendError, BackendResult, BufferId, ClearValue, DxgiFormat, FenceHandle, HeapId, ImageId,
    MemoryKind, MemoryPool, PlacedSubresourceFootprint, QueueKind, ResourceDesc, SampleDesc,
    SparseBindOp, StreamedAllocInfo, SubresourceFootprint,
};

use super::device::VkDevice;
use super::handles::HandleTable;
use super::memory::{AllocToken, MemoryManager, align_up, vk_err};

mod helpers;
mod store;
mod store_vk;
#[cfg(test)]
mod tests;

pub use helpers::{resolve_texel_buffer_view_range, vk_format_texel_block_size};
use helpers::*;

const DIM_BUFFER: u32 = 1;
const DIM_TEXTURE1D: u32 = 2;
const DIM_TEXTURE2D: u32 = 3;
const DIM_TEXTURE3D: u32 = 4;

const FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;
const FLAG_ALLOW_DEPTH_STENCIL: u32 = 0x2;
const FLAG_ALLOW_UNORDERED_ACCESS: u32 = 0x4;
const FLAG_DENY_SHADER_RESOURCE: u32 = 0x8;

const ROW_PITCH_ALIGNMENT: u64 = 256;
const SUBRESOURCE_PLACEMENT_ALIGNMENT: u64 = 512;
const DUMMY_ZERO_BUFFER_SIZE: u64 = 64 << 10;
const RT_POOL_MAX_BUFFER_BYTES: u64 = 32 << 20;
const RT_POOL_MAX_TOTAL_BYTES: u64 = 64 << 20;
const RT_POOL_MAX_COUNT: usize = 64;

pub fn is_depth_dxgi(fmt: DxgiFormat) -> bool {
    matches!(
        fmt.0,
        19..=22 | 40 | 44..=47 | 55 | 118..=120 | 191
    )
}

pub fn dxgi_to_vk_format(fmt: DxgiFormat, is_depth: bool) -> vk::Format {
    match fmt.0 {
        0 => vk::Format::UNDEFINED,
        1 | 2 => vk::Format::R32G32B32A32_SFLOAT,
        3 => vk::Format::R32G32B32A32_UINT,
        4 => vk::Format::R32G32B32A32_SINT,
        5 | 6 => vk::Format::R32G32B32_SFLOAT,
        7 => vk::Format::R32G32B32_UINT,
        8 => vk::Format::R32G32B32_SINT,
        9 | 10 => vk::Format::R16G16B16A16_SFLOAT,
        11 => vk::Format::R16G16B16A16_UNORM,
        12 => vk::Format::R16G16B16A16_UINT,
        13 => vk::Format::R16G16B16A16_SNORM,
        14 => vk::Format::R16G16B16A16_SINT,
        15 | 16 => vk::Format::R32G32_SFLOAT,
        17 => vk::Format::R32G32_UINT,
        18 => vk::Format::R32G32_SINT,
        19..=22 => vk::Format::D32_SFLOAT_S8_UINT,
        23 | 24 => vk::Format::A2B10G10R10_UNORM_PACK32,
        25 => vk::Format::A2B10G10R10_UINT_PACK32,
        26 => vk::Format::B10G11R11_UFLOAT_PACK32,
        27 | 28 => vk::Format::R8G8B8A8_UNORM,
        29 => vk::Format::R8G8B8A8_SRGB,
        30 => vk::Format::R8G8B8A8_UINT,
        31 => vk::Format::R8G8B8A8_SNORM,
        32 => vk::Format::R8G8B8A8_SINT,
        33 | 34 => vk::Format::R16G16_SFLOAT,
        35 => vk::Format::R16G16_UNORM,
        36 => vk::Format::R16G16_UINT,
        37 => vk::Format::R16G16_SNORM,
        38 => vk::Format::R16G16_SINT,
        39 => {
            if is_depth {
                vk::Format::D32_SFLOAT
            } else {
                vk::Format::R32_UINT
            }
        }
        40 => vk::Format::D32_SFLOAT,
        41 => vk::Format::R32_SFLOAT,
        42 => vk::Format::R32_UINT,
        43 => vk::Format::R32_SINT,
        44..=47 => vk::Format::D24_UNORM_S8_UINT,
        48 | 49 => vk::Format::R8G8_UNORM,
        50 => vk::Format::R8G8_UINT,
        51 => vk::Format::R8G8_SNORM,
        52 => vk::Format::R8G8_SINT,
        53 => {
            if is_depth {
                vk::Format::D16_UNORM
            } else {
                vk::Format::R16_UNORM
            }
        }
        54 => vk::Format::R16_SFLOAT,
        55 => vk::Format::D16_UNORM,
        56 => vk::Format::R16_UNORM,
        57 => vk::Format::R16_UINT,
        58 => vk::Format::R16_SNORM,
        59 => vk::Format::R16_SINT,
        60 | 61 => vk::Format::R8_UNORM,
        62 => vk::Format::R8_UINT,
        63 => vk::Format::R8_SNORM,
        64 => vk::Format::R8_SINT,
        65 => vk::Format::A8_UNORM_KHR,
        67 => vk::Format::E5B9G9R9_UFLOAT_PACK32,
        68 => vk::Format::G8B8G8R8_422_UNORM,
        69 => vk::Format::B8G8R8G8_422_UNORM,
        70 | 71 => vk::Format::BC1_RGBA_UNORM_BLOCK,
        72 => vk::Format::BC1_RGBA_SRGB_BLOCK,
        73 | 74 => vk::Format::BC2_UNORM_BLOCK,
        75 => vk::Format::BC2_SRGB_BLOCK,
        76 | 77 => vk::Format::BC3_UNORM_BLOCK,
        78 => vk::Format::BC3_SRGB_BLOCK,
        79 | 80 => vk::Format::BC4_UNORM_BLOCK,
        81 => vk::Format::BC4_SNORM_BLOCK,
        82 | 83 => vk::Format::BC5_UNORM_BLOCK,
        84 => vk::Format::BC5_SNORM_BLOCK,
        85 => vk::Format::R5G6B5_UNORM_PACK16,
        86 => vk::Format::A1R5G5B5_UNORM_PACK16,
        87 | 88 | 90 | 92 => vk::Format::B8G8R8A8_UNORM,
        89 => vk::Format::A2B10G10R10_UNORM_PACK32,
        91 | 93 => vk::Format::B8G8R8A8_SRGB,
        94 | 95 => vk::Format::BC6H_UFLOAT_BLOCK,
        96 => vk::Format::BC6H_SFLOAT_BLOCK,
        97 | 98 => vk::Format::BC7_UNORM_BLOCK,
        99 => vk::Format::BC7_SRGB_BLOCK,
        100 => vk::Format::R8G8B8A8_UNORM,
        101 => vk::Format::A2B10G10R10_UNORM_PACK32,
        102 => vk::Format::R16G16B16A16_UNORM,
        103 | 106 => vk::Format::G8_B8R8_2PLANE_420_UNORM,
        104 => vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
        105 => vk::Format::G16_B16R16_2PLANE_420_UNORM,
        107 => vk::Format::G8B8G8R8_422_UNORM,
        115 => vk::Format::A4R4G4B4_UNORM_PACK16,
        116 => vk::Format::B10G11R11_UFLOAT_PACK32,
        117 => vk::Format::A2B10G10R10_UNORM_PACK32,
        118..=120 => vk::Format::D24_UNORM_S8_UINT,
        189 => vk::Format::A2B10G10R10_SNORM_PACK32,
        190 => vk::Format::R4G4_UNORM_PACK8,
        191 => vk::Format::D24_UNORM_S8_UINT,
        _ => vk::Format::UNDEFINED,
    }
}

pub fn vk_format_aspect(fmt: vk::Format) -> vk::ImageAspectFlags {
    match fmt {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT => vk::ImageAspectFlags::DEPTH,
        vk::Format::D16_UNORM_S8_UINT
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        vk::Format::S8_UINT => vk::ImageAspectFlags::STENCIL,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

fn is_clearable_vk_format(fmt: vk::Format) -> bool {
    !matches!(
        fmt,
        vk::Format::UNDEFINED
            | vk::Format::BC1_RGBA_UNORM_BLOCK
            | vk::Format::BC1_RGBA_SRGB_BLOCK
            | vk::Format::BC2_UNORM_BLOCK
            | vk::Format::BC2_SRGB_BLOCK
            | vk::Format::BC3_UNORM_BLOCK
            | vk::Format::BC3_SRGB_BLOCK
            | vk::Format::BC4_UNORM_BLOCK
            | vk::Format::BC4_SNORM_BLOCK
            | vk::Format::BC5_UNORM_BLOCK
            | vk::Format::BC5_SNORM_BLOCK
            | vk::Format::BC6H_UFLOAT_BLOCK
            | vk::Format::BC6H_SFLOAT_BLOCK
            | vk::Format::BC7_UNORM_BLOCK
            | vk::Format::BC7_SRGB_BLOCK
            | vk::Format::G8B8G8R8_422_UNORM
            | vk::Format::B8G8R8G8_422_UNORM
            | vk::Format::G8_B8R8_2PLANE_420_UNORM
            | vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
            | vk::Format::G16_B16R16_2PLANE_420_UNORM
    )
}

#[derive(Clone, Copy, Debug)]
pub struct VkBufferEntry {
    pub buffer: vk::Buffer,
    pub alloc: Option<AllocToken>,
    pub gpu_va: u64,
    pub mapped: Option<*mut u8>,
    pub desc: ResourceDesc,
    pub vk_size: u64,
    pub pool: MemoryPool,
    pub sparse: bool,
}

unsafe impl Send for VkBufferEntry {}
unsafe impl Sync for VkBufferEntry {}

#[derive(Clone, Copy, Debug)]
pub struct VkImageEntry {
    pub image: vk::Image,
    pub alloc: Option<AllocToken>,
    pub desc: ResourceDesc,
    pub vk_format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    pub usage: vk::ImageUsageFlags,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub swapchain_owned: bool,
    pub can_clear: bool,
}

unsafe impl Send for VkImageEntry {}
unsafe impl Sync for VkImageEntry {}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ImageViewKey {
    view_type: i32,
    format: i32,
    aspect: u32,
    base_mip: u32,
    mip_count: u32,
    base_layer: u32,
    layer_count: u32,
    swizzle: [i32; 4],
    usage: vk::ImageUsageFlags,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct BufferViewKey {
    format: i32,
    offset: u64,
    range: u64,
}

struct ViewCache<K, V> {
    alive: RwLock<bool>,
    map: Mutex<HashMap<K, V>>,
}

impl<K: Eq + std::hash::Hash, V: Copy> ViewCache<K, V> {
    fn new() -> Self {
        Self {
            alive: RwLock::new(true),
            map: Mutex::new(HashMap::new()),
        }
    }

    #[inline]
    fn get_cached(&self, key: &K) -> Option<V> {
        self.map
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .copied()
    }

    fn get_or_create(
        &self,
        key: K,
        kind: &'static str,
        create: impl FnOnce() -> BackendResult<V>,
        destroy: impl FnOnce(V),
    ) -> BackendResult<V> {
        // Hold per-resource alive read lock outside table and map locks so destruction waits.
        let alive = self.alive.read().unwrap_or_else(|e| e.into_inner());
        if !*alive {
            return Err(BackendError::InvalidHandle(kind));
        }
        if let Some(view) = self.get_cached(&key) {
            return Ok(view);
        }
        let created = create()?;
        let duplicate = {
            let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
            match map.entry(key) {
                Entry::Occupied(occ) => Some(*occ.get()),
                Entry::Vacant(vac) => {
                    vac.insert(created);
                    None
                }
            }
        };
        if let Some(existing) = duplicate {
            destroy(created);
            return Ok(existing);
        }
        Ok(created)
    }

    fn destroy_all(&self, mut destroy: impl FnMut(V)) {
        let mut alive = self.alive.write().unwrap_or_else(|e| e.into_inner());
        *alive = false;
        let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
        for (_, view) in map.drain() {
            destroy(view);
        }
    }
}

struct BufferRecord {
    entry: VkBufferEntry,
    views: ViewCache<BufferViewKey, vk::BufferView>,
}

impl BufferRecord {
    fn new(entry: VkBufferEntry) -> Self {
        Self {
            entry,
            views: ViewCache::new(),
        }
    }
}

struct ImageRecord {
    entry: VkImageEntry,
    views: ViewCache<ImageViewKey, vk::ImageView>,
    swapchain_uninit: AtomicBool,
}

impl ImageRecord {
    fn new(entry: VkImageEntry) -> Self {
        Self {
            swapchain_uninit: AtomicBool::new(entry.swapchain_owned),
            entry,
            views: ViewCache::new(),
        }
    }
}

#[inline]
fn buffer_parts(id: BufferId) -> (u32, u32) {
    (id.index(), id.generation())
}

#[inline]
fn image_parts(id: ImageId) -> (u32, u32) {
    (id.index(), id.generation())
}

struct PooledRtBuffer {
    buffer: vk::Buffer,
    alloc: AllocToken,
    gpu_va: u64,
    vk_size: u64,
}

struct RtBufferPool {
    entries: Vec<PooledRtBuffer>,
    total_bytes: u64,
}

impl RtBufferPool {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            total_bytes: 0,
        }
    }

    fn try_pop(&mut self, min_size: u64) -> Option<PooledRtBuffer> {
        let max_size = min_size.saturating_mul(2).max(4096);
        let mut best_idx: Option<usize> = None;
        let mut best_size = u64::MAX;
        for (i, entry) in self.entries.iter().enumerate() {
            if entry.vk_size >= min_size && entry.vk_size <= max_size && entry.vk_size < best_size {
                best_size = entry.vk_size;
                best_idx = Some(i);
            }
        }
        let idx = best_idx?;
        let item = self.entries.swap_remove(idx);
        self.total_bytes = self.total_bytes.saturating_sub(item.vk_size);
        Some(item)
    }

    fn try_push(&mut self, item: PooledRtBuffer) -> Option<PooledRtBuffer> {
        if self.entries.len() < RT_POOL_MAX_COUNT
            && self.total_bytes.saturating_add(item.vk_size) <= RT_POOL_MAX_TOTAL_BYTES
        {
            self.total_bytes = self.total_bytes.saturating_add(item.vk_size);
            self.entries.push(item);
            None
        } else {
            Some(item)
        }
    }
}

pub struct ResourceStore {
    device: Arc<VkDevice>,
    memory: Arc<MemoryManager>,
    buffers: HandleTable<Arc<BufferRecord>>,
    images: HandleTable<Arc<ImageRecord>>,
    bda_index: RwLock<BTreeMap<u64, (vk::Buffer, u64)>>,
    dummy_zero: Option<(vk::Buffer, AllocToken, u64)>,
    has_pending_inits: AtomicBool,
    pending_init_images: Mutex<Vec<ImageId>>,
    pending_zero_buffers: Mutex<Vec<BufferId>>,
    rt_buffer_pool: Mutex<RtBufferPool>,
}

impl Drop for ResourceStore {
    fn drop(&mut self) {
        if let Ok(mut rt_pool) = self.rt_buffer_pool.lock() {
            for item in rt_pool.entries.drain(..) {
                unsafe {
                    self.device.raw.destroy_buffer(item.buffer, None);
                }
                self.memory.free(item.alloc);
            }
            rt_pool.total_bytes = 0;
        }
        if let Some((buffer, token, _)) = self.dummy_zero.take() {
            unsafe {
                self.device.raw.destroy_buffer(buffer, None);
            }
            self.memory.free(token);
        }
        for record in self.images.drain_all() {
            self.destroy_image_record(&record);
        }
        for record in self.buffers.drain_all() {
            self.destroy_buffer_views(&record);
            unsafe {
                self.device.raw.destroy_buffer(record.entry.buffer, None);
            }
            if let Some(token) = record.entry.alloc {
                self.memory.free(token);
            }
        }
    }
}

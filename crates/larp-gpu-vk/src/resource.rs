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

impl ResourceStore {
    pub fn new(device: Arc<VkDevice>, memory: Arc<MemoryManager>) -> Self {
        let dummy_zero = alloc_dummy_zero(&device, &memory);
        Self {
            device,
            memory,
            buffers: HandleTable::new(),
            images: HandleTable::new(),
            bda_index: RwLock::new(BTreeMap::new()),
            dummy_zero,
            has_pending_inits: AtomicBool::new(false),
            pending_init_images: Mutex::new(Vec::new()),
            pending_zero_buffers: Mutex::new(Vec::new()),
            rt_buffer_pool: Mutex::new(RtBufferPool::new()),
        }
    }

    pub fn drain_pending_inits(&self) -> (Vec<VkImageEntry>, Vec<VkBufferEntry>) {
        if !self.has_pending_inits.swap(false, Ordering::AcqRel) {
            return (Vec::new(), Vec::new());
        }
        let img_ids = {
            let mut g = self
                .pending_init_images
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *g)
        };
        let buf_ids = {
            let mut g = self
                .pending_zero_buffers
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *g)
        };
        let images = img_ids
            .into_iter()
            .filter_map(|id| self.images.with(id, image_parts, |r| r.entry))
            .collect();
        let buffers = buf_ids
            .into_iter()
            .filter_map(|id| self.buffers.with(id, buffer_parts, |r| r.entry))
            .collect();
        (images, buffers)
    }

    pub fn take_swapchain_first_use(&self, id: ImageId) -> bool {
        self.images
            .with(id, image_parts, |r| {
                r.swapchain_uninit.swap(false, Ordering::AcqRel)
            })
            .unwrap_or(false)
    }

    pub fn resolve_buffer_va(&self, va: u64) -> Option<(vk::Buffer, u64, u64)> {
        if va == 0 {
            return None;
        }
        let bda = self.bda_index.read().unwrap();
        let (&base, &(buffer, size)) = bda.range(..=va).next_back()?;
        let offset = va.checked_sub(base)?;
        if offset < size {
            Some((buffer, offset, size - offset))
        } else {
            None
        }
    }

    pub fn dummy_zero_buffer(&self) -> (vk::Buffer, u64) {
        self.dummy_zero
            .map_or((vk::Buffer::null(), 0), |(buf, _, size)| (buf, size))
    }

    pub fn create_buffer(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        uav: bool,
        accel_struct: bool,
    ) -> BackendResult<BufferId> {
        self.create_buffer_impl(kind, pool, size, uav, accel_struct, true)
    }

    pub fn create_buffer_no_zero(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        uav: bool,
        accel_struct: bool,
    ) -> BackendResult<BufferId> {
        self.create_buffer_impl(kind, pool, size, uav, accel_struct, false)
    }

    fn create_buffer_impl(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        uav: bool,
        accel_struct: bool,
        zero_init: bool,
    ) -> BackendResult<BufferId> {
        let byte_size = size.max(1);
        let vk_size = if kind == MemoryKind::Card {
            align_up(byte_size, 4)
        } else {
            byte_size
        };
        if buffer_uses_rt_pool(kind, pool, self.device.caps.raytracing_tier, vk_size)
            && let Some(reused) = self
                .rt_buffer_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .try_pop(vk_size)
        {
            if reused.gpu_va != 0 {
                self.bda_index
                    .write()
                    .unwrap()
                    .insert(reused.gpu_va, (reused.buffer, byte_size));
            }
            let entry = VkBufferEntry {
                buffer: reused.buffer,
                alloc: Some(reused.alloc),
                gpu_va: reused.gpu_va,
                mapped: reused.alloc.mapped,
                desc: buffer_resource_desc(byte_size, uav),
                vk_size: reused.vk_size,
                pool,
                sparse: false,
            };
            let id = self
                .buffers
                .insert(BufferId::from_parts, Arc::new(BufferRecord::new(entry)));
            return Ok(id);
        }
        let usage = self.buffer_usage(accel_struct);
        let buffer = self.create_vk_buffer(
            vk_size,
            usage,
            vk::BufferCreateFlags::empty(),
            "vkCreateBuffer",
        )?;
        let req = unsafe { self.device.raw.get_buffer_memory_requirements(buffer) };
        let token = match self.memory.allocate(kind, pool, req, true) {
            Ok(t) => t,
            Err(e) => {
                unsafe {
                    self.device.raw.destroy_buffer(buffer, None);
                }
                return Err(e);
            }
        };
        if let Err(e) = unsafe {
            self.device
                .raw
                .bind_buffer_memory(buffer, token.memory, token.offset)
        } {
            self.memory.free(token);
            unsafe {
                self.device.raw.destroy_buffer(buffer, None);
            }
            return Err(vk_err(e, "vkBindBufferMemory"));
        }
        let gpu_va = self.query_buffer_bda(buffer);
        if gpu_va != 0 {
            self.bda_index
                .write()
                .unwrap()
                .insert(gpu_va, (buffer, byte_size));
        }
        let entry = VkBufferEntry {
            buffer,
            alloc: Some(token),
            gpu_va,
            mapped: token.mapped,
            desc: buffer_resource_desc(byte_size, uav),
            vk_size,
            pool,
            sparse: false,
        };
        let id = self
            .buffers
            .insert(BufferId::from_parts, Arc::new(BufferRecord::new(entry)));
        // Only GPU-only Card buffers are GPU-zeroed; host-mapped UploadCard/CardMapped must keep CPU writes intact.
        if buffer_needs_gpu_zero_init(kind, zero_init, size, accel_struct, pool) {
            self.pending_zero_buffers
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(id);
            self.has_pending_inits.store(true, Ordering::Release);
        }
        Ok(id)
    }

    pub fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        size: u64,
        uav: bool,
    ) -> BackendResult<BufferId> {
        let heap_entry = self
            .memory
            .get_heap(heap)
            .ok_or(BackendError::InvalidHandle("heap"))?;
        let byte_size = size.max(1);
        let usage = self.buffer_usage(false);
        let buffer = self.create_vk_buffer(
            byte_size,
            usage,
            vk::BufferCreateFlags::empty(),
            "vkCreateBuffer(placed)",
        )?;
        if let Err(e) = unsafe {
            self.device
                .raw
                .bind_buffer_memory(buffer, heap_entry.memory, offset)
        } {
            unsafe {
                self.device.raw.destroy_buffer(buffer, None);
            }
            return Err(vk_err(e, "vkBindBufferMemory(placed)"));
        }
        let gpu_va = self.query_buffer_bda(buffer);
        if gpu_va != 0 {
            self.bda_index
                .write()
                .unwrap()
                .insert(gpu_va, (buffer, byte_size));
        }
        let mapped = heap_entry.mapped.map(|p| unsafe { p.add(offset as usize) });
        let entry = VkBufferEntry {
            buffer,
            alloc: None,
            gpu_va,
            mapped,
            desc: buffer_resource_desc(byte_size, uav),
            vk_size: byte_size,
            pool: heap_entry.pool,
            sparse: false,
        };
        Ok(self
            .buffers
            .insert(BufferId::from_parts, Arc::new(BufferRecord::new(entry))))
    }

    pub fn create_reserved_buffer(
        &self,
        size: u64,
        _initial_state: u32,
    ) -> BackendResult<BufferId> {
        if !self.device.has_sparse_buffer {
            return Err(BackendError::Unsupported(
                "sparse buffer residency not supported".into(),
            ));
        }
        let byte_size = size.max(1);
        let usage = self.buffer_usage(true);
        let flags = vk::BufferCreateFlags::SPARSE_BINDING
            | vk::BufferCreateFlags::SPARSE_RESIDENCY
            | vk::BufferCreateFlags::SPARSE_ALIASED;
        let buffer = self.create_vk_buffer(byte_size, usage, flags, "vkCreateBuffer(sparse)")?;
        let gpu_va = self.query_buffer_bda(buffer);
        if gpu_va != 0 {
            self.bda_index
                .write()
                .unwrap()
                .insert(gpu_va, (buffer, byte_size));
        }
        let entry = VkBufferEntry {
            buffer,
            alloc: None,
            gpu_va,
            mapped: None,
            desc: buffer_resource_desc(byte_size, true),
            vk_size: byte_size,
            pool: MemoryPool::RayTracing,
            sparse: true,
        };
        Ok(self
            .buffers
            .insert(BufferId::from_parts, Arc::new(BufferRecord::new(entry))))
    }

    fn destroy_buffer_views(&self, record: &BufferRecord) {
        record.views.destroy_all(|view| unsafe {
            self.device.raw.destroy_buffer_view(view, None);
        });
    }

    fn destroy_image_views(&self, record: &ImageRecord) {
        record.views.destroy_all(|view| unsafe {
            self.device.raw.destroy_image_view(view, None);
        });
    }

    fn destroy_image_record(&self, record: &ImageRecord) {
        self.destroy_image_views(record);
        if !record.entry.swapchain_owned {
            unsafe {
                self.device.raw.destroy_image(record.entry.image, None);
            }
            if let Some(token) = record.entry.alloc {
                self.memory.free(token);
            }
        }
    }

    pub fn destroy_buffer(&self, id: BufferId) {
        let Some(record) = self.buffers.remove(id, buffer_parts) else {
            return;
        };
        if record.entry.gpu_va != 0 {
            let mut bda = self.bda_index.write().unwrap();
            if bda
                .get(&record.entry.gpu_va)
                .is_some_and(|&(b, _)| b == record.entry.buffer)
            {
                bda.remove(&record.entry.gpu_va);
            }
        }
        self.destroy_buffer_views(&record);
        if !record.entry.sparse
            && let Some(token) = record.entry.alloc
            && buffer_uses_rt_pool(
                token.kind,
                record.entry.pool,
                self.device.caps.raytracing_tier,
                record.entry.vk_size,
            )
        {
            let candidate = PooledRtBuffer {
                buffer: record.entry.buffer,
                alloc: token,
                gpu_va: record.entry.gpu_va,
                vk_size: record.entry.vk_size,
            };
            if self
                .rt_buffer_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .try_push(candidate)
                .is_none()
            {
                return;
            }
        }
        unsafe {
            self.device.raw.destroy_buffer(record.entry.buffer, None);
        }
        if let Some(token) = record.entry.alloc {
            self.memory.free(token);
        }
    }

    pub fn get_buffer(&self, id: BufferId) -> Option<VkBufferEntry> {
        self.buffers.with(id, buffer_parts, |r| r.entry)
    }

    pub fn buffer_gpu_address(&self, id: BufferId) -> u64 {
        self.get_buffer(id).map_or(0, |e| e.gpu_va)
    }

    pub fn buffer_mapped_ptr(&self, id: BufferId) -> Option<*mut u8> {
        self.get_buffer(id).and_then(|e| e.mapped)
    }

    pub fn buffer_desc(&self, id: BufferId) -> ResourceDesc {
        self.get_buffer(id).map_or_default(|e| e.desc)
    }

    pub fn create_image(
        &self,
        pool: MemoryPool,
        desc: &ResourceDesc,
        _initial_layout: u32,
        castable_formats: &[DxgiFormat],
        _clear_value: Option<ClearValue>,
    ) -> BackendResult<ImageId> {
        let (image, vk_format, aspect, usage, can_clear) =
            self.create_vk_image(desc, castable_formats, false)?;
        let req = unsafe { self.device.raw.get_image_memory_requirements(image) };
        let token = match self.memory.allocate(MemoryKind::Card, pool, req, false) {
            Ok(t) => t,
            Err(e) => {
                unsafe {
                    self.device.raw.destroy_image(image, None);
                }
                return Err(e);
            }
        };
        if let Err(e) = unsafe {
            self.device
                .raw
                .bind_image_memory(image, token.memory, token.offset)
        } {
            self.memory.free(token);
            unsafe {
                self.device.raw.destroy_image(image, None);
            }
            return Err(vk_err(e, "vkBindImageMemory"));
        }
        let mip_levels = effective_mip_levels(desc);
        let array_layers = if desc.dimension == DIM_TEXTURE3D {
            1
        } else {
            u32::from(desc.depth_or_array_size).max(1)
        };
        let entry = VkImageEntry {
            image,
            alloc: Some(token),
            desc: *desc,
            vk_format,
            aspect,
            usage,
            mip_levels,
            array_layers,
            swapchain_owned: false,
            can_clear,
        };
        let id = self
            .images
            .insert(ImageId::from_parts, Arc::new(ImageRecord::new(entry)));
        self.pending_init_images
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(id);
        self.has_pending_inits.store(true, Ordering::Release);
        Ok(id)
    }

    pub fn create_placed_image(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &ResourceDesc,
        _initial_layout: u32,
        castable_formats: &[DxgiFormat],
        _clear_value: Option<ClearValue>,
    ) -> BackendResult<ImageId> {
        let heap_entry = self
            .memory
            .get_heap(heap)
            .ok_or(BackendError::InvalidHandle("heap"))?;
        let (image, vk_format, aspect, usage, can_clear) =
            self.create_vk_image(desc, castable_formats, true)?;
        let req = unsafe { self.device.raw.get_image_memory_requirements(image) };
        if (req.alignment > 0 && offset % req.alignment != 0)
            || offset
                .checked_add(req.size)
                .is_none_or(|end| end > heap_entry.size)
        {
            unsafe {
                self.device.raw.destroy_image(image, None);
            }
            return Err(BackendError::InvalidArgument(format!(
                "placed image offset={offset} size={} alignment={} out of bounds for heap size={}",
                req.size, req.alignment, heap_entry.size
            )));
        }
        if let Err(e) = unsafe {
            self.device
                .raw
                .bind_image_memory(image, heap_entry.memory, offset)
        } {
            unsafe {
                self.device.raw.destroy_image(image, None);
            }
            return Err(vk_err(e, "vkBindImageMemory(placed)"));
        }
        let mip_levels = effective_mip_levels(desc);
        let array_layers = if desc.dimension == DIM_TEXTURE3D {
            1
        } else {
            u32::from(desc.depth_or_array_size).max(1)
        };
        let entry = VkImageEntry {
            image,
            alloc: None,
            desc: *desc,
            vk_format,
            aspect,
            usage,
            mip_levels,
            array_layers,
            swapchain_owned: false,
            can_clear,
        };
        Ok(self
            .images
            .insert(ImageId::from_parts, Arc::new(ImageRecord::new(entry))))
    }

    pub fn alloc_streamed_image(
        &self,
        desc: &ResourceDesc,
        _initial_state: u32,
        may_grow: bool,
    ) -> BackendResult<(ImageId, StreamedAllocInfo)> {
        let (image, vk_format, aspect, usage, can_clear) =
            self.create_vk_image(desc, &[], false)?;
        let req = unsafe { self.device.raw.get_image_memory_requirements(image) };
        let (token, info) = match self.memory.allocate_streamed_texture(req, may_grow) {
            Ok(res) => res,
            Err(e) => {
                unsafe {
                    self.device.raw.destroy_image(image, None);
                }
                return Err(e);
            }
        };
        if let Err(e) = unsafe {
            self.device
                .raw
                .bind_image_memory(image, token.memory, token.offset)
        } {
            self.memory.free(token);
            unsafe {
                self.device.raw.destroy_image(image, None);
            }
            return Err(vk_err(e, "vkBindImageMemory(streamed)"));
        }
        let mip_levels = effective_mip_levels(desc);
        let array_layers = if desc.dimension == DIM_TEXTURE3D {
            1
        } else {
            u32::from(desc.depth_or_array_size).max(1)
        };
        let entry = VkImageEntry {
            image,
            alloc: Some(token),
            desc: *desc,
            vk_format,
            aspect,
            usage,
            mip_levels,
            array_layers,
            swapchain_owned: false,
            can_clear,
        };
        let id = self
            .images
            .insert(ImageId::from_parts, Arc::new(ImageRecord::new(entry)));
        self.pending_init_images
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(id);
        self.has_pending_inits.store(true, Ordering::Release);
        Ok((id, info))
    }

    pub fn register_swapchain_image(
        &self,
        image: vk::Image,
        desc: ResourceDesc,
        vk_format: vk::Format,
    ) -> ImageId {
        let entry = VkImageEntry {
            image,
            alloc: None,
            desc,
            vk_format,
            aspect: vk_format_aspect(vk_format),
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC,
            mip_levels: effective_mip_levels(&desc),
            array_layers: u32::from(desc.depth_or_array_size).max(1),
            swapchain_owned: true,
            can_clear: false,
        };
        self.images
            .insert(ImageId::from_parts, Arc::new(ImageRecord::new(entry)))
    }

    pub fn unregister_swapchain_image(&self, id: ImageId) {
        let Some(record) = self.images.remove(id, image_parts) else {
            return;
        };
        self.destroy_image_views(&record);
    }

    pub fn destroy_image(&self, id: ImageId) {
        let Some(record) = self.images.remove(id, image_parts) else {
            return;
        };
        self.destroy_image_record(&record);
    }

    pub fn get_image(&self, id: ImageId) -> Option<VkImageEntry> {
        self.images.with(id, image_parts, |r| r.entry)
    }

    pub fn image_desc(&self, id: ImageId) -> ResourceDesc {
        self.get_image(id).map_or_default(|e| e.desc)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_or_create_image_view(
        &self,
        id: ImageId,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        swizzle: vk::ComponentMapping,
    ) -> BackendResult<vk::ImageView> {
        self.get_or_create_image_view_with_usage(
            id,
            view_type,
            format,
            aspect,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            swizzle,
            vk::ImageUsageFlags::empty(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_or_create_image_view_with_usage(
        &self,
        id: ImageId,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        swizzle: vk::ComponentMapping,
        usage: vk::ImageUsageFlags,
    ) -> BackendResult<vk::ImageView> {
        let format = if format == vk::Format::A8_UNORM_KHR && !self.device.has_maintenance5 {
            vk::Format::R8_UNORM
        } else {
            format
        };
        let key = ImageViewKey {
            view_type: view_type.as_raw(),
            format: format.as_raw(),
            aspect: aspect.as_raw(),
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            swizzle: [
                swizzle.r.as_raw(),
                swizzle.g.as_raw(),
                swizzle.b.as_raw(),
                swizzle.a.as_raw(),
            ],
            usage,
        };
        enum ViewLookup {
            Hit(vk::ImageView),
            Miss(Arc<ImageRecord>),
        }
        let record = match self
            .images
            .with(id, image_parts, |record| {
                if let Some(view) = record.views.get_cached(&key) {
                    ViewLookup::Hit(view)
                } else {
                    ViewLookup::Miss(Arc::clone(record))
                }
            })
            .ok_or(BackendError::InvalidHandle("image"))?
        {
            ViewLookup::Hit(view) => return Ok(view),
            ViewLookup::Miss(record) => record,
        };
        record.views.get_or_create(
            key,
            "image",
            || {
                let mut usage_info = vk::ImageViewUsageCreateInfo::default().usage(usage);
                let mut info = vk::ImageViewCreateInfo::default()
                    .image(record.entry.image)
                    .view_type(view_type)
                    .format(format)
                    .components(swizzle)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: base_mip,
                        level_count: mip_count,
                        base_array_layer: base_layer,
                        layer_count,
                    });
                if !usage.is_empty() {
                    info = info.push_next(&mut usage_info);
                }
                unsafe {
                    self.device
                        .raw
                        .create_image_view(&info, None)
                        .map_err(|e| vk_err(e, "vkCreateImageView"))
                }
            },
            |view| unsafe {
                self.device.raw.destroy_image_view(view, None);
            },
        )
    }

    pub fn get_or_create_buffer_view(
        &self,
        id: BufferId,
        format: vk::Format,
        offset: u64,
        range: u64,
    ) -> BackendResult<vk::BufferView> {
        let format = if format == vk::Format::A8_UNORM_KHR && !self.device.has_maintenance5 {
            vk::Format::R8_UNORM
        } else {
            format
        };
        let min_align = self.device.min_texel_buffer_offset_alignment;
        let block_size = vk_format_texel_block_size(format);
        enum BufferViewLookup {
            Hit(vk::BufferView),
            Miss(Arc<BufferRecord>, BufferViewKey),
        }
        let (record, key) = match self
            .buffers
            .with(id, buffer_parts, |record| {
                let (aligned_offset, aligned_range) = resolve_texel_buffer_view_range(
                    offset,
                    range,
                    record.entry.vk_size,
                    min_align,
                    block_size,
                );
                let key = BufferViewKey {
                    format: format.as_raw(),
                    offset: aligned_offset,
                    range: aligned_range,
                };
                if let Some(view) = record.views.get_cached(&key) {
                    BufferViewLookup::Hit(view)
                } else {
                    BufferViewLookup::Miss(Arc::clone(record), key)
                }
            })
            .ok_or(BackendError::InvalidHandle("buffer"))?
        {
            BufferViewLookup::Hit(view) => return Ok(view),
            BufferViewLookup::Miss(record, key) => (record, key),
        };
        record.views.get_or_create(
            key,
            "buffer",
            || {
                let info = vk::BufferViewCreateInfo::default()
                    .buffer(record.entry.buffer)
                    .format(format)
                    .offset(key.offset)
                    .range(key.range);
                unsafe {
                    self.device
                        .raw
                        .create_buffer_view(&info, None)
                        .map_err(|e| vk_err(e, "vkCreateBufferView"))
                }
            },
            |view| unsafe {
                self.device.raw.destroy_buffer_view(view, None);
            },
        )
    }

    pub fn resource_allocation_info(&self, desc: &ResourceDesc) -> (u64, u64) {
        if desc.dimension == DIM_BUFFER {
            let align = desc.alignment.max(64 << 10);
            let size = align_up(desc.width.max(1), 64 << 10);
            return (size, align);
        }
        if let Ok((image, _, _, _, _)) = self.create_vk_image(desc, &[], false) {
            let req = unsafe { self.device.raw.get_image_memory_requirements(image) };
            unsafe {
                self.device.raw.destroy_image(image, None);
            }
            return (req.size, req.alignment.max(4096));
        }
        let align = if desc.sample_desc.count > 1 {
            4 << 20
        } else {
            64 << 10
        };
        let total = self.copyable_footprints(desc, 0, total_subresources(desc), 0, &mut []);
        (align_up(total.max(1), align), desc.alignment.max(align))
    }

    pub fn copyable_footprints(
        &self,
        desc: &ResourceDesc,
        first_sub: u32,
        num_subs: u32,
        base_offset: u64,
        out: &mut [PlacedSubresourceFootprint],
    ) -> u64 {
        if num_subs == 0 {
            return 0;
        }
        if desc.dimension == DIM_BUFFER {
            if first_sub == 0 {
                if let Some(dst) = out.first_mut() {
                    *dst = PlacedSubresourceFootprint {
                        offset: base_offset,
                        footprint: SubresourceFootprint {
                            format: DxgiFormat::UNKNOWN,
                            width: desc.width as u32,
                            height: 1,
                            depth: 1,
                            row_pitch: desc.width as u32,
                        },
                    };
                }
                return desc.width;
            }
            return 0;
        }

        let mips = effective_mip_levels(desc);
        let array_layers = if desc.dimension == DIM_TEXTURE3D {
            1
        } else {
            u32::from(desc.depth_or_array_size).max(1)
        };
        let depth0 = if desc.dimension == DIM_TEXTURE3D {
            u32::from(desc.depth_or_array_size).max(1)
        } else {
            1
        };
        let subs_per_plane = mips.saturating_mul(array_layers).max(1);
        let (base_bpe, base_block) = dxgi_element_layout(desc.format);

        let mut cursor = base_offset;
        for i in 0..num_subs {
            let sub = first_sub + i;
            let plane = sub / subs_per_plane;
            let mip = (sub % subs_per_plane) % mips;
            let (bpe, block, sub_fmt) = if plane == 1 && is_depth_dxgi(desc.format) {
                (1u64, 1u32, DxgiFormat::R8_UINT)
            } else {
                (base_bpe, base_block, desc.format)
            };
            let w = ((desc.width as u32) >> mip).max(1);
            let h = (desc.height >> mip).max(1);
            let d = (depth0 >> mip).max(1);
            let blocks_x = w.div_ceil(block);
            let blocks_y = h.div_ceil(block);
            let row_bytes = u64::from(blocks_x) * bpe;
            let row_pitch = align_up(row_bytes, ROW_PITCH_ALIGNMENT);
            let sub_offset = if i == 0 {
                cursor
            } else {
                align_up(cursor, SUBRESOURCE_PLACEMENT_ALIGNMENT)
            };
            if let Some(dst) = out.get_mut(i as usize) {
                *dst = PlacedSubresourceFootprint {
                    offset: sub_offset,
                    footprint: SubresourceFootprint {
                        format: sub_fmt,
                        width: w,
                        height: h,
                        depth: d,
                        row_pitch: row_pitch as u32,
                    },
                };
            }
            cursor = sub_offset + row_pitch * u64::from(blocks_y) * u64::from(d);
        }
        cursor.saturating_sub(base_offset)
    }

    pub fn bind_sparse(
        &self,
        queue: QueueKind,
        ops: &[SparseBindOp],
        wait_fence: Option<(FenceHandle, u64)>,
        signal_fence: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        let mut vk_ops = Vec::with_capacity(ops.len());
        for op in ops {
            let buf = self
                .get_buffer(op.buffer)
                .ok_or(BackendError::InvalidHandle("buffer"))?;
            let heap_bind = match op.heap {
                Some((heap_id, heap_tile)) => {
                    let heap = self
                        .memory
                        .get_heap(heap_id)
                        .ok_or(BackendError::InvalidHandle("heap"))?;
                    Some((heap.memory, heap_tile))
                }
                None => None,
            };
            vk_ops.push((buf.buffer, op.tile_offset, op.tile_count, heap_bind));
        }
        self.memory
            .queue_bind_sparse(queue, &vk_ops, wait_fence, signal_fence)
    }

    fn create_vk_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        flags: vk::BufferCreateFlags,
        context: &'static str,
    ) -> BackendResult<vk::Buffer> {
        let sharing_families = self.device.buffer_sharing_families();
        let mut create_info = vk::BufferCreateInfo::default()
            .flags(flags)
            .size(size)
            .usage(usage);
        if let Some(ref families) = sharing_families {
            create_info = create_info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families);
        } else {
            create_info = create_info.sharing_mode(vk::SharingMode::EXCLUSIVE);
        }
        unsafe {
            self.device
                .raw
                .create_buffer(&create_info, None)
                .map_err(|e| vk_err(e, context))
        }
    }

    fn buffer_usage(&self, accel_struct: bool) -> vk::BufferUsageFlags {
        let mut usage = vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;
        if accel_struct || self.device.caps.raytracing_tier > 0 {
            usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        }
        usage
    }

    fn query_buffer_bda(&self, buffer: vk::Buffer) -> u64 {
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        unsafe { self.device.raw.get_buffer_device_address(&info) }
    }

    fn create_vk_image(
        &self,
        desc: &ResourceDesc,
        castable_formats: &[DxgiFormat],
        alias: bool,
    ) -> BackendResult<(
        vk::Image,
        vk::Format,
        vk::ImageAspectFlags,
        vk::ImageUsageFlags,
        bool,
    )> {
        let is_depth = is_depth_dxgi(desc.format) || (desc.flags & FLAG_ALLOW_DEPTH_STENCIL) != 0;
        let mut vk_format = dxgi_to_vk_format(desc.format, is_depth);
        if vk_format == vk::Format::A8_UNORM_KHR && !self.device.has_maintenance5 {
            vk_format = vk::Format::R8_UNORM;
        }
        if vk_format == vk::Format::UNDEFINED {
            return Err(BackendError::InvalidArgument(format!(
                "unsupported DXGI format {}",
                desc.format.0
            )));
        }
        let aspect = vk_format_aspect(vk_format);
        let image_type = match desc.dimension {
            DIM_TEXTURE1D => vk::ImageType::TYPE_1D,
            DIM_TEXTURE2D => vk::ImageType::TYPE_2D,
            DIM_TEXTURE3D => vk::ImageType::TYPE_3D,
            other => {
                return Err(BackendError::InvalidArgument(format!(
                    "invalid image dimension {other}"
                )));
            }
        };
        let mip_levels = effective_mip_levels(desc);
        let (depth, array_layers) = if image_type == vk::ImageType::TYPE_3D {
            (u32::from(desc.depth_or_array_size).max(1), 1)
        } else {
            (1, u32::from(desc.depth_or_array_size).max(1))
        };
        let samples = sample_count_flags(desc.sample_desc.count);

        let mut flags = vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        if alias {
            flags |= vk::ImageCreateFlags::ALIAS;
        }
        if image_type == vk::ImageType::TYPE_2D
            && array_layers >= 6
            && desc.width == u64::from(desc.height)
            && samples == vk::SampleCountFlags::TYPE_1
        {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if image_type == vk::ImageType::TYPE_3D {
            flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }

        let fmt_props = unsafe {
            self.device
                .instance
                .instance
                .get_physical_device_format_properties(
                    self.device.instance.physical_device,
                    vk_format,
                )
        };
        let supports_transfer_dst = fmt_props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::TRANSFER_DST);
        let can_clear = supports_transfer_dst && is_clearable_vk_format(vk_format);

        let mut usage = vk::ImageUsageFlags::TRANSFER_SRC;
        if supports_transfer_dst {
            usage |= vk::ImageUsageFlags::TRANSFER_DST;
        }
        if (desc.flags & FLAG_DENY_SHADER_RESOURCE) == 0 {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }
        if is_depth {
            // Vulkan forbids STORAGE on depth/stencil; Depth-UAV twins handle UAV access.
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        } else {
            if (desc.flags & FLAG_ALLOW_RENDER_TARGET) != 0 {
                usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
            }
            if (desc.flags & FLAG_ALLOW_UNORDERED_ACCESS) != 0 {
                usage |= vk::ImageUsageFlags::STORAGE;
            }
        }

        let format_list = build_format_list(
            desc,
            vk_format,
            is_depth,
            castable_formats,
            self.device.has_maintenance5,
        );
        let mut format_list_info =
            vk::ImageFormatListCreateInfo::default().view_formats(&format_list);

        let mut create_info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(image_type)
            .format(vk_format)
            .extent(vk::Extent3D {
                width: (desc.width as u32).max(1),
                height: desc.height.max(1),
                depth,
            })
            .mip_levels(mip_levels)
            .array_layers(array_layers)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if !format_list.is_empty() {
            create_info = create_info.push_next(&mut format_list_info);
        }

        let image = unsafe {
            self.device
                .raw
                .create_image(&create_info, None)
                .map_err(|e| vk_err(e, "vkCreateImage"))?
        };
        Ok((image, vk_format, aspect, usage, can_clear))
    }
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

fn alloc_dummy_zero(
    device: &VkDevice,
    memory: &MemoryManager,
) -> Option<(vk::Buffer, AllocToken, u64)> {
    let usage = vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST;
    let create_info = vk::BufferCreateInfo::default()
        .size(DUMMY_ZERO_BUFFER_SIZE)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { device.raw.create_buffer(&create_info, None).ok()? };
    let req = unsafe { device.raw.get_buffer_memory_requirements(buffer) };
    let token = match memory.allocate(MemoryKind::Upload, MemoryPool::Upload, req, false) {
        Ok(t) => t,
        Err(_) => {
            unsafe {
                device.raw.destroy_buffer(buffer, None);
            }
            return None;
        }
    };
    if unsafe {
        device
            .raw
            .bind_buffer_memory(buffer, token.memory, token.offset)
    }
    .is_err()
    {
        memory.free(token);
        unsafe {
            device.raw.destroy_buffer(buffer, None);
        }
        return None;
    }
    if let Some(ptr) = token.mapped {
        unsafe {
            std::ptr::write_bytes(ptr, 0, DUMMY_ZERO_BUFFER_SIZE as usize);
        }
    }
    Some((buffer, token, DUMMY_ZERO_BUFFER_SIZE))
}

fn buffer_uses_rt_pool(
    kind: MemoryKind,
    pool: MemoryPool,
    raytracing_tier: u32,
    vk_size: u64,
) -> bool {
    kind == MemoryKind::Card
        && pool == MemoryPool::RayTracing
        && raytracing_tier > 0
        && vk_size <= RT_POOL_MAX_BUFFER_BYTES
}

fn buffer_needs_gpu_zero_init(
    kind: MemoryKind,
    zero_init: bool,
    size: u64,
    accel_struct: bool,
    pool: MemoryPool,
) -> bool {
    zero_init
        && kind == MemoryKind::Card
        && size > 0
        && !accel_struct
        && pool != MemoryPool::RayTracing
}

fn buffer_resource_desc(size: u64, uav: bool) -> ResourceDesc {
    ResourceDesc {
        dimension: DIM_BUFFER,
        alignment: 64 << 10,
        width: size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::UNKNOWN,
        sample_desc: SampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        flags: if uav { FLAG_ALLOW_UNORDERED_ACCESS } else { 0 },
    }
}

fn sample_count_flags(count: u32) -> vk::SampleCountFlags {
    match count {
        0 | 1 => vk::SampleCountFlags::TYPE_1,
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        16 => vk::SampleCountFlags::TYPE_16,
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

fn effective_mip_levels(desc: &ResourceDesc) -> u32 {
    if desc.mip_levels > 0 {
        return u32::from(desc.mip_levels);
    }
    let max_dim = (desc.width as u32)
        .max(desc.height)
        .max(if desc.dimension == DIM_TEXTURE3D {
            u32::from(desc.depth_or_array_size)
        } else {
            1
        })
        .max(1);
    u32::BITS - max_dim.leading_zeros()
}

fn total_subresources(desc: &ResourceDesc) -> u32 {
    let mips = effective_mip_levels(desc);
    let layers = if desc.dimension == DIM_TEXTURE3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    mips.saturating_mul(layers).max(1)
}

fn dxgi_element_layout(fmt: DxgiFormat) -> (u64, u32) {
    match fmt.0 {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=18 => (8, 1),
        19..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (4, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => (4, 1),
    }
}

fn build_format_list(
    desc: &ResourceDesc,
    vk_format: vk::Format,
    is_depth: bool,
    castable_formats: &[DxgiFormat],
    has_maintenance5: bool,
) -> Vec<vk::Format> {
    let mut list = Vec::with_capacity(8);
    push_unique(&mut list, vk_format);

    let family: &[vk::Format] = match desc.format.0 {
        1..=4 => &[
            vk::Format::R32G32B32A32_SFLOAT,
            vk::Format::R32G32B32A32_UINT,
            vk::Format::R32G32B32A32_SINT,
        ],
        5..=8 => &[
            vk::Format::R32G32B32_SFLOAT,
            vk::Format::R32G32B32_UINT,
            vk::Format::R32G32B32_SINT,
        ],
        9..=14 => &[
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::R16G16B16A16_UNORM,
            vk::Format::R16G16B16A16_UINT,
            vk::Format::R16G16B16A16_SNORM,
            vk::Format::R16G16B16A16_SINT,
        ],
        15..=18 => &[
            vk::Format::R32G32_SFLOAT,
            vk::Format::R32G32_UINT,
            vk::Format::R32G32_SINT,
        ],
        23..=25 => &[
            vk::Format::A2B10G10R10_UNORM_PACK32,
            vk::Format::A2B10G10R10_UINT_PACK32,
        ],
        27..=32 => &[
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R8G8B8A8_SRGB,
            vk::Format::R8G8B8A8_UINT,
            vk::Format::R8G8B8A8_SNORM,
            vk::Format::R8G8B8A8_SINT,
        ],
        33..=38 => &[
            vk::Format::R16G16_SFLOAT,
            vk::Format::R16G16_UNORM,
            vk::Format::R16G16_UINT,
            vk::Format::R16G16_SNORM,
            vk::Format::R16G16_SINT,
        ],
        39..=43 => {
            if is_depth {
                &[vk::Format::D32_SFLOAT]
            } else {
                &[
                    vk::Format::R32_SFLOAT,
                    vk::Format::R32_UINT,
                    vk::Format::R32_SINT,
                ]
            }
        }
        48..=52 => &[
            vk::Format::R8G8_UNORM,
            vk::Format::R8G8_UINT,
            vk::Format::R8G8_SNORM,
            vk::Format::R8G8_SINT,
        ],
        53..=59 => {
            if is_depth {
                &[vk::Format::D16_UNORM]
            } else {
                &[
                    vk::Format::R16_SFLOAT,
                    vk::Format::R16_UNORM,
                    vk::Format::R16_UINT,
                    vk::Format::R16_SNORM,
                    vk::Format::R16_SINT,
                ]
            }
        }
        60..=64 => &[
            vk::Format::R8_UNORM,
            vk::Format::R8_UINT,
            vk::Format::R8_SNORM,
            vk::Format::R8_SINT,
        ],
        70..=72 => &[
            vk::Format::BC1_RGBA_UNORM_BLOCK,
            vk::Format::BC1_RGBA_SRGB_BLOCK,
        ],
        73..=75 => &[vk::Format::BC2_UNORM_BLOCK, vk::Format::BC2_SRGB_BLOCK],
        76..=78 => &[vk::Format::BC3_UNORM_BLOCK, vk::Format::BC3_SRGB_BLOCK],
        79..=81 => &[vk::Format::BC4_UNORM_BLOCK, vk::Format::BC4_SNORM_BLOCK],
        82..=84 => &[vk::Format::BC5_UNORM_BLOCK, vk::Format::BC5_SNORM_BLOCK],
        87 | 88 | 90..=93 => &[vk::Format::B8G8R8A8_UNORM, vk::Format::B8G8R8A8_SRGB],
        94..=96 => &[vk::Format::BC6H_UFLOAT_BLOCK, vk::Format::BC6H_SFLOAT_BLOCK],
        97..=99 => &[vk::Format::BC7_UNORM_BLOCK, vk::Format::BC7_SRGB_BLOCK],
        _ => &[],
    };
    for &f in family {
        push_unique(&mut list, f);
    }

    if !is_depth && desc.sample_desc.count <= 1 {
        if vk_format == vk::Format::R32_UINT && (desc.flags & FLAG_ALLOW_UNORDERED_ACCESS) != 0 {
            push_unique(&mut list, vk::Format::E5B9G9R9_UFLOAT_PACK32);
        } else if vk_format == vk::Format::E5B9G9R9_UFLOAT_PACK32 {
            push_unique(&mut list, vk::Format::R32_UINT);
        }
    }

    for &cf in castable_formats {
        let mut vk_cf = dxgi_to_vk_format(cf, is_depth);
        if vk_cf == vk::Format::A8_UNORM_KHR && !has_maintenance5 {
            vk_cf = vk::Format::R8_UNORM;
        }
        if vk_cf != vk::Format::UNDEFINED {
            push_unique(&mut list, vk_cf);
        }
    }
    list
}

fn push_unique(list: &mut Vec<vk::Format>, fmt: vk::Format) {
    if !list.contains(&fmt) {
        list.push(fmt);
    }
}

pub fn vk_format_texel_block_size(fmt: vk::Format) -> u64 {
    match fmt {
        vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT => 16,
        vk::Format::R32G32B32_SFLOAT
        | vk::Format::R32G32B32_UINT
        | vk::Format::R32G32B32_SINT => 12,
        vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32G32_SFLOAT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32_SINT => 8,
        vk::Format::R8G8_UNORM
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8_SNORM
        | vk::Format::R8G8_SINT
        | vk::Format::R16_SFLOAT
        | vk::Format::R16_UNORM
        | vk::Format::R16_UINT
        | vk::Format::R16_SNORM
        | vk::Format::R16_SINT
        | vk::Format::R5G6B5_UNORM_PACK16
        | vk::Format::A1R5G5B5_UNORM_PACK16
        | vk::Format::A4R4G4B4_UNORM_PACK16 => 2,
        vk::Format::R8_UNORM
        | vk::Format::R8_UINT
        | vk::Format::R8_SNORM
        | vk::Format::R8_SINT
        | vk::Format::A8_UNORM_KHR
        | vk::Format::R4G4_UNORM_PACK8 => 1,
        _ => 4,
    }
}

pub fn resolve_texel_buffer_view_range(
    offset: u64,
    range: u64,
    vk_size: u64,
    min_align: u64,
    texel_block_size: u64,
) -> (u64, u64) {
    let align = min_align.max(1);
    let bpe = texel_block_size.max(1);
    let clamped_offset = offset.min(vk_size);
    let aligned_offset = if align.is_power_of_two() {
        clamped_offset & !(align - 1)
    } else {
        (clamped_offset / align) * align
    };
    let delta = clamped_offset - aligned_offset;
    let avail = vk_size.saturating_sub(aligned_offset);
    if range == vk::WHOLE_SIZE {
        return (aligned_offset, vk::WHOLE_SIZE);
    }
    let expanded = range.saturating_add(delta).min(avail);
    if expanded == 0 || expanded >= avail {
        return (aligned_offset, vk::WHOLE_SIZE);
    }
    let aligned_range = align_up(expanded, bpe);
    if aligned_range >= avail {
        (aligned_offset, vk::WHOLE_SIZE)
    } else {
        (aligned_offset, aligned_range)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_texel_buffer_view_range_aligns_offset_and_expands_range() {
        assert_eq!(resolve_texel_buffer_view_range(4, 16, 256, 16, 4), (0, 20));
        assert_eq!(resolve_texel_buffer_view_range(24, 32, 256, 16, 8), (16, 40));
        assert_eq!(
            resolve_texel_buffer_view_range(4, 252, 256, 16, 4),
            (0, vk::WHOLE_SIZE)
        );
        assert_eq!(
            resolve_texel_buffer_view_range(4, vk::WHOLE_SIZE, 256, 16, 4),
            (0, vk::WHOLE_SIZE)
        );
        assert_eq!(resolve_texel_buffer_view_range(4, 12, 256, 16, 12), (0, 24));
        assert_eq!(resolve_texel_buffer_view_range(16, 64, 256, 16, 4), (16, 64));
    }

    #[test]
    fn view_cache_deduplicates_concurrent_creation_outside_lock() {
        use std::sync::{Barrier, Condvar};
        use std::thread;

        let cache = Arc::new(ViewCache::<u32, u64>::new());
        let barrier = Arc::new(Barrier::new(2));
        let destroyed = Arc::new(Mutex::new(Vec::new()));

        let spawn_creator = |val: u64| {
            let cache = Arc::clone(&cache);
            let barrier = Arc::clone(&barrier);
            let destroyed = Arc::clone(&destroyed);
            thread::spawn(move || {
                cache
                    .get_or_create(
                        42,
                        "image",
                        || {
                            barrier.wait();
                            Ok(val)
                        },
                        |dup| destroyed.lock().unwrap().push(dup),
                    )
                    .expect("view creation should succeed")
            })
        };

        let t1 = spawn_creator(100);
        let t2 = spawn_creator(101);
        let v1 = t1.join().unwrap();
        let v2 = t2.join().unwrap();
        assert_eq!(v1, v2);
        assert!(v1 == 100 || v1 == 101);
        {
            let d = destroyed.lock().unwrap();
            assert_eq!(d.len(), 1);
            assert_ne!(d[0], v1);
        }
        cache.destroy_all(|v| destroyed.lock().unwrap().push(v));
        let mut all = destroyed.lock().unwrap().clone();
        all.sort_unstable();
        assert_eq!(all, vec![100, 101]);

        let gate = Arc::new((Mutex::new((false, false, false)), Condvar::new()));
        let destroy_done = Arc::new(AtomicBool::new(false));
        let cache2 = Arc::new(ViewCache::<u32, u64>::new());
        let destroyed2 = Arc::new(Mutex::new(Vec::new()));

        let t_create = {
            let cache2 = Arc::clone(&cache2);
            let gate = Arc::clone(&gate);
            let destroyed2 = Arc::clone(&destroyed2);
            thread::spawn(move || {
                cache2.get_or_create(
                    7,
                    "image",
                    || {
                        let mut st = gate.0.lock().unwrap();
                        st.0 = true;
                        gate.1.notify_all();
                        while !st.2 {
                            st = gate.1.wait(st).unwrap();
                        }
                        Ok(55)
                    },
                    |dup| destroyed2.lock().unwrap().push(dup),
                )
            })
        };

        {
            let mut st = gate.0.lock().unwrap();
            while !st.0 {
                st = gate.1.wait(st).unwrap();
            }
        }

        let t_destroy = {
            let cache2 = Arc::clone(&cache2);
            let gate = Arc::clone(&gate);
            let destroyed2 = Arc::clone(&destroyed2);
            let destroy_done = Arc::clone(&destroy_done);
            thread::spawn(move || {
                {
                    let mut st = gate.0.lock().unwrap();
                    st.1 = true;
                    gate.1.notify_all();
                }
                cache2.destroy_all(|v| destroyed2.lock().unwrap().push(v));
                destroy_done.store(true, Ordering::Release);
            })
        };

        {
            let mut st = gate.0.lock().unwrap();
            while !st.1 {
                st = gate.1.wait(st).unwrap();
            }
            assert!(!destroy_done.load(Ordering::Acquire));
            st.2 = true;
            gate.1.notify_all();
        }

        assert_eq!(t_create.join().unwrap().unwrap(), 55);
        t_destroy.join().unwrap();
        assert!(destroy_done.load(Ordering::Acquire));
        assert_eq!(*destroyed2.lock().unwrap(), vec![55]);
        let post = cache2.get_or_create(
            8,
            "image",
            || panic!("must not invoke create after destroy_all"),
            |_| {},
        );
        assert!(matches!(post, Err(BackendError::InvalidHandle("image"))));
    }

    #[test]
    fn upload_card_skips_gpu_zero_init_and_unmapped_rt_pool() {
        assert!(buffer_uses_rt_pool(
            MemoryKind::Card,
            MemoryPool::RayTracing,
            11,
            4096
        ));
        assert!(!buffer_uses_rt_pool(
            MemoryKind::UploadCard,
            MemoryPool::RayTracing,
            11,
            4096
        ));
        assert!(buffer_needs_gpu_zero_init(
            MemoryKind::Card,
            true,
            4096,
            false,
            MemoryPool::Copies
        ));
        assert!(!buffer_needs_gpu_zero_init(
            MemoryKind::UploadCard,
            true,
            4096,
            false,
            MemoryPool::Upload
        ));
        assert!(!buffer_needs_gpu_zero_init(
            MemoryKind::CardMapped,
            true,
            4096,
            false,
            MemoryPool::Copies
        ));
    }
}

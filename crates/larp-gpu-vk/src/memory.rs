use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use ash::vk;
use larp_gpu_abi::{
    BackendError, BackendResult, FenceHandle, HeapId, MemoryKind, MemoryPool, QueueKind,
    StreamedAllocInfo, StreamedStats, VideoMemoryInfo,
};

use super::device::VkDevice;

mod import;
mod manager;
mod tlsf;
#[cfg(test)]
mod tests;

use tlsf::*;

const BUFFER_SLAB_SIZE: u64 = 128 << 20;
const STREAMED_LARGE_BLOCK: u64 = 64 << 20;
const STREAMED_SMALL_BLOCK: u64 = 16 << 20;
const STREAMED_SMALL_THRESHOLD: u64 = 128 << 10;
const SPARSE_TILE_BYTES: u64 = 64 << 10;
const REBAR_MIN_HEAP_BYTES: u64 = 1024 * 1024 * 1024;

const TLSF_FL_COUNT: usize = 64;
const TLSF_SL_LOG2: usize = 3;
const TLSF_SL_COUNT: usize = 1 << TLSF_SL_LOG2;
const TLSF_BIN_COUNT: usize = TLSF_FL_COUNT * TLSF_SL_COUNT;
const NODE_NONE: u32 = u32::MAX;

const BUCKET_GENERAL: u8 = 0;
const BUCKET_STREAMED_LARGE: u8 = 1;
const BUCKET_STREAMED_SMALL: u8 = 2;

#[derive(Clone, Copy, Debug)]
pub struct AllocToken {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    pub size: u64,
    pub mapped: Option<*mut u8>,
    pub slab_id: Option<u64>,
    pub pool: MemoryPool,
    pub kind: MemoryKind,
}

unsafe impl Send for AllocToken {}
unsafe impl Sync for AllocToken {}

#[derive(Clone, Copy, Debug)]
pub struct HeapEntry {
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub kind: MemoryKind,
    pub pool: MemoryPool,
    pub mapped: Option<*mut u8>,
}

unsafe impl Send for HeapEntry {}
unsafe impl Sync for HeapEntry {}

struct Slab {
    memory: vk::DeviceMemory,
    size: u64,
    memory_type: u32,
    mapped: Option<*mut u8>,
    bda: bool,
    bucket: u8,
    free_list: TlsfFreeList,
    used_bytes: u64,
    alloc_count: u32,
}

unsafe impl Send for Slab {}

impl Slab {
    fn new(
        memory: vk::DeviceMemory,
        size: u64,
        memory_type: u32,
        mapped: Option<*mut u8>,
        bda: bool,
        bucket: u8,
    ) -> Self {
        Self {
            memory,
            size,
            memory_type,
            mapped,
            bda,
            bucket,
            free_list: TlsfFreeList::new(size),
            used_bytes: 0,
            alloc_count: 0,
        }
    }

    fn try_alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        let aligned = self.free_list.try_alloc(size, align)?;
        self.used_bytes += size;
        self.alloc_count += 1;
        Some(aligned)
    }

    fn free_range(&mut self, offset: u64, size: u64) {
        self.free_list.free_range(offset, size);
        self.used_bytes = self.used_bytes.saturating_sub(size);
        self.alloc_count = self.alloc_count.saturating_sub(1);
    }
}

struct SlabPoolInner {
    next_slab_id: u64,
    slabs: HashMap<u64, Slab>,
    by_bucket: HashMap<(u32, bool, bool, u8), Vec<u64>>,
}

struct HeapSlot {
    generation: u32,
    entry: Option<HeapEntry>,
}

struct HeapTableInner {
    slots: Vec<HeapSlot>,
    free: Vec<u32>,
}

impl HeapTableInner {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
        }
    }

    fn insert(&mut self, entry: HeapEntry) -> HeapId {
        if let Some(index) = self.free.pop() {
            let slot = &mut self.slots[index as usize];
            slot.entry = Some(entry);
            HeapId::from_parts(index, slot.generation)
        } else {
            let index = self.slots.len() as u32;
            self.slots.push(HeapSlot {
                generation: 1,
                entry: Some(entry),
            });
            HeapId::from_parts(index, 1)
        }
    }

    fn get(&self, id: HeapId) -> Option<HeapEntry> {
        let slot = self.slots.get(id.index() as usize)?;
        if slot.generation == id.generation() {
            slot.entry
        } else {
            None
        }
    }

    fn remove(&mut self, id: HeapId) -> Option<HeapEntry> {
        let index = id.index() as usize;
        let slot = self.slots.get_mut(index)?;
        if slot.generation != id.generation() {
            return None;
        }
        let entry = slot.entry.take()?;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free.push(id.index());
        Some(entry)
    }
}

pub struct MemoryManager {
    device: Arc<VkDevice>,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    rebar_mem_type: Option<u32>,
    slabs: Mutex<SlabPoolInner>,
    heaps: RwLock<HeapTableInner>,
    pool_card: [AtomicU64; MemoryPool::COUNT],
    pool_pc: [AtomicU64; MemoryPool::COUNT],
    streamed_heaps_bytes: AtomicU64,
    streamed_taken_bytes: AtomicU64,
    streamed_block_count: AtomicU64,
    streamed_pooled_bytes: AtomicU64,
}

impl Drop for MemoryManager {
    fn drop(&mut self) {
        if let Ok(mut heaps) = self.heaps.write() {
            for slot in &mut heaps.slots {
                if let Some(entry) = slot.entry.take() {
                    unsafe {
                        if entry.mapped.is_some() {
                            self.device.raw.unmap_memory(entry.memory);
                        }
                        self.device.raw.free_memory(entry.memory, None);
                    }
                }
            }
        }
        if let Ok(mut guard) = self.slabs.lock() {
            for (_, slab) in guard.slabs.drain() {
                unsafe {
                    if slab.mapped.is_some() {
                        self.device.raw.unmap_memory(slab.memory);
                    }
                    self.device.raw.free_memory(slab.memory, None);
                }
            }
        }
    }
}

fn detect_rebar_memory_type(mem_props: &vk::PhysicalDeviceMemoryProperties) -> Option<(u32, u64)> {
    use vk::MemoryPropertyFlags as F;
    let required = F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT;
    let forbidden =
        F::PROTECTED | F::DEVICE_UNCACHED_AMD | F::DEVICE_COHERENT_AMD | F::LAZILY_ALLOCATED;
    let count = (mem_props.memory_type_count as usize).min(mem_props.memory_types.len());
    let heap_count = (mem_props.memory_heap_count as usize).min(mem_props.memory_heaps.len());
    let mut best: Option<(u32, u64, bool)> = None;
    for idx in 0..count {
        let mt = mem_props.memory_types[idx];
        if !mt.property_flags.contains(required) || mt.property_flags.intersects(forbidden) {
            continue;
        }
        let heap_idx = mt.heap_index as usize;
        if heap_idx >= heap_count {
            continue;
        }
        let heap_size = mem_props.memory_heaps[heap_idx].size;
        if heap_size < REBAR_MIN_HEAP_BYTES {
            continue;
        }
        let uncached = !mt.property_flags.contains(F::HOST_CACHED);
        let replace = match best {
            None => true,
            Some((_, best_size, best_uncached)) => {
                (uncached && !best_uncached)
                    || (uncached == best_uncached && heap_size > best_size)
            }
        };
        if replace {
            best = Some((idx as u32, heap_size, uncached));
        }
    }
    best.map(|(idx, size, _)| (idx, size))
}

pub(crate) fn select_memory_type_from_props(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    rebar_mem_type: Option<u32>,
    type_bits: u32,
    kind: MemoryKind,
) -> BackendResult<(u32, bool)> {
    use vk::MemoryPropertyFlags as F;
    if kind == MemoryKind::UploadCard
        && let Some(idx) = rebar_mem_type
        && idx < mem_props.memory_type_count
        && (type_bits & (1u32 << idx)) != 0
    {
        return Ok((idx, true));
    }
    let prefs: &[(F, F)] = match kind {
        MemoryKind::Card => &[
            (F::DEVICE_LOCAL, F::HOST_VISIBLE),
            (F::DEVICE_LOCAL, F::empty()),
            (F::empty(), F::empty()),
        ],
        MemoryKind::CardMapped => &[
            (
                F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT,
                F::empty(),
            ),
            (F::HOST_VISIBLE | F::HOST_COHERENT, F::HOST_CACHED),
            (F::HOST_VISIBLE | F::HOST_COHERENT, F::empty()),
            (F::HOST_VISIBLE, F::empty()),
        ],
        MemoryKind::Upload | MemoryKind::UploadCard => &[
            (
                F::HOST_VISIBLE | F::HOST_COHERENT,
                F::DEVICE_LOCAL | F::HOST_CACHED,
            ),
            (F::HOST_VISIBLE | F::HOST_COHERENT, F::DEVICE_LOCAL),
            (F::HOST_VISIBLE | F::HOST_COHERENT, F::HOST_CACHED),
            (F::HOST_VISIBLE | F::HOST_COHERENT, F::empty()),
            (F::HOST_VISIBLE, F::empty()),
        ],
        MemoryKind::ReadBack | MemoryKind::Shared => &[
            (
                F::HOST_VISIBLE | F::HOST_CACHED | F::HOST_COHERENT,
                F::empty(),
            ),
            (F::HOST_VISIBLE | F::HOST_CACHED, F::empty()),
            (F::HOST_VISIBLE | F::HOST_COHERENT, F::empty()),
            (F::HOST_VISIBLE, F::empty()),
        ],
    };

    let count = mem_props.memory_type_count;
    for &(required, forbidden) in prefs {
        for idx in 0..count {
            if (type_bits & (1u32 << idx)) == 0 {
                continue;
            }
            let flags = mem_props.memory_types[idx as usize].property_flags;
            if flags.contains(required) && !flags.intersects(forbidden) {
                return Ok((idx, flags.contains(F::HOST_VISIBLE)));
            }
        }
    }

    Err(BackendError::OutOfMemory(format!(
        "no matching Vulkan memory type for {kind:?} (bits=0x{type_bits:x})"
    )))
}

#[inline]
fn wants_mapping(kind: MemoryKind) -> bool {
    matches!(
        kind,
        MemoryKind::Upload
            | MemoryKind::UploadCard
            | MemoryKind::ReadBack
            | MemoryKind::Shared
            | MemoryKind::CardMapped
    )
}

#[inline]
fn is_card_place(kind: MemoryKind, has_rebar: bool) -> bool {
    matches!(kind, MemoryKind::Card | MemoryKind::CardMapped)
        || (kind == MemoryKind::UploadCard && has_rebar)
}

#[inline]
pub(crate) fn align_up(value: u64, align: u64) -> u64 {
    if align <= 1 {
        return value;
    }
    if align.is_power_of_two() {
        (value + align - 1) & !(align - 1)
    } else {
        value.div_ceil(align) * align
    }
}

#[inline]
pub(crate) fn vk_err(result: vk::Result, context: &str) -> BackendError {
    match result {
        vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
            BackendError::OutOfMemory(format!("{context}: {result:?}"))
        }
        vk::Result::ERROR_DEVICE_LOST => BackendError::DeviceLost(format!("{context}: {result:?}")),
        _ => BackendError::Driver {
            code: i64::from(result.as_raw()),
            message: format!("{context}: {result:?}"),
        },
    }
}

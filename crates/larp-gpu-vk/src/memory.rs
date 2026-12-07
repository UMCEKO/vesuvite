use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use ash::vk;
use larp_gpu_abi::{
    BackendError, BackendResult, FenceHandle, HeapId, MemoryKind, MemoryPool, QueueKind,
    StreamedAllocInfo, StreamedStats, VideoMemoryInfo,
};

use super::device::VkDevice;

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

#[derive(Clone, Copy, Debug)]
struct FreeNode {
    start: u64,
    len: u64,
    prev: u32,
    next: u32,
    bin: u16,
}

struct TlsfFreeList {
    fl_bitmap: u64,
    sl_bitmaps: [u8; TLSF_FL_COUNT],
    heads: [u32; TLSF_BIN_COUNT],
    nodes: Vec<FreeNode>,
    free_nodes: Vec<u32>,
    by_offset: BTreeMap<u64, u32>,
}

impl TlsfFreeList {
    fn new(size: u64) -> Self {
        let mut list = Self {
            fl_bitmap: 0,
            sl_bitmaps: [0u8; TLSF_FL_COUNT],
            heads: [NODE_NONE; TLSF_BIN_COUNT],
            nodes: Vec::new(),
            free_nodes: Vec::new(),
            by_offset: BTreeMap::new(),
        };
        if size > 0 {
            list.insert_block(0, size);
        }
        list
    }

    fn insert_block(&mut self, start: u64, len: u64) {
        debug_assert!(len > 0);
        let (fl, sl) = tlsf_mapping_insert(len);
        let bin = fl * TLSF_SL_COUNT + sl;
        let old_head = self.heads[bin];
        let node = FreeNode {
            start,
            len,
            prev: NODE_NONE,
            next: old_head,
            bin: bin as u16,
        };
        let node_idx = if let Some(idx) = self.free_nodes.pop() {
            self.nodes[idx as usize] = node;
            idx
        } else {
            let idx = self.nodes.len() as u32;
            self.nodes.push(node);
            idx
        };
        if old_head != NODE_NONE {
            self.nodes[old_head as usize].prev = node_idx;
        }
        self.heads[bin] = node_idx;
        self.sl_bitmaps[fl] |= 1u8 << sl;
        self.fl_bitmap |= 1u64 << fl;
        self.by_offset.insert(start, node_idx);
    }

    fn remove_block(&mut self, node_idx: u32) {
        let node = self.nodes[node_idx as usize];
        let bin = node.bin as usize;
        let fl = bin / TLSF_SL_COUNT;
        let sl = bin % TLSF_SL_COUNT;
        if node.prev != NODE_NONE {
            self.nodes[node.prev as usize].next = node.next;
        } else {
            self.heads[bin] = node.next;
        }
        if node.next != NODE_NONE {
            self.nodes[node.next as usize].prev = node.prev;
        }
        if self.heads[bin] == NODE_NONE {
            self.sl_bitmaps[fl] &= !(1u8 << sl);
            if self.sl_bitmaps[fl] == 0 {
                self.fl_bitmap &= !(1u64 << fl);
            }
        }
        self.by_offset.remove(&node.start);
        self.free_nodes.push(node_idx);
    }

    #[inline]
    fn find_suitable_bin(&self, fl: usize, sl: usize) -> Option<(usize, usize)> {
        if fl >= TLSF_FL_COUNT {
            return None;
        }
        let sl_map = self.sl_bitmaps[fl] & (!0u8 << sl);
        if sl_map != 0 {
            return Some((fl, sl_map.trailing_zeros() as usize));
        }
        if fl + 1 >= TLSF_FL_COUNT {
            return None;
        }
        let fl_map = self.fl_bitmap & (!0u64 << (fl + 1));
        if fl_map == 0 {
            return None;
        }
        let next_fl = fl_map.trailing_zeros() as usize;
        let next_sl = self.sl_bitmaps[next_fl].trailing_zeros() as usize;
        Some((next_fl, next_sl))
    }

    fn alloc_from_node(&mut self, node_idx: u32, size: u64, aligned: u64) -> u64 {
        let node = self.nodes[node_idx as usize];
        let start = node.start;
        let end = start + node.len;
        let alloc_end = aligned + size;
        self.remove_block(node_idx);
        if aligned > start {
            self.insert_block(start, aligned - start);
        }
        if alloc_end < end {
            self.insert_block(alloc_end, end - alloc_end);
        }
        aligned
    }

    fn try_alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        if size == 0 || self.fl_bitmap == 0 {
            return None;
        }
        let align = align.max(1);
        let (min_fl, min_sl) = tlsf_mapping_insert(size);

        // O(1) tight-fit peek reuses aligned holes before jumping to the guaranteed-fit bin.
        if let Some((fl, sl)) = self.find_suitable_bin(min_fl, min_sl) {
            let head = self.heads[fl * TLSF_SL_COUNT + sl];
            let node = self.nodes[head as usize];
            if let Some(aligned) = fits_aligned(node.start, node.len, size, align) {
                return Some(self.alloc_from_node(head, size, aligned));
            }
        }

        let guar_bin = size
            .checked_add(align - 1)
            .and_then(tlsf_mapping_search_ceil);
        if let Some((guar_fl, guar_sl)) = guar_bin
            && let Some((fl, sl)) = self.find_suitable_bin(guar_fl, guar_sl)
        {
            let head = self.heads[fl * TLSF_SL_COUNT + sl];
            let node = self.nodes[head as usize];
            if let Some(aligned) = fits_aligned(node.start, node.len, size, align) {
                return Some(self.alloc_from_node(head, size, aligned));
            }
        }

        let limit_bin = guar_bin.map_or(TLSF_BIN_COUNT, |(fl, sl)| fl * TLSF_SL_COUNT + sl);
        let mut cur = Some((min_fl, min_sl));
        while let Some((fl, sl)) = cur {
            let Some((found_fl, found_sl)) = self.find_suitable_bin(fl, sl) else {
                break;
            };
            let bin = found_fl * TLSF_SL_COUNT + found_sl;
            if bin >= limit_bin {
                break;
            }
            let mut idx = self.heads[bin];
            while idx != NODE_NONE {
                let node = self.nodes[idx as usize];
                if let Some(aligned) = fits_aligned(node.start, node.len, size, align) {
                    return Some(self.alloc_from_node(idx, size, aligned));
                }
                idx = node.next;
            }
            cur = next_tlsf_bin(found_fl, found_sl);
        }
        None
    }

    fn free_range(&mut self, offset: u64, size: u64) {
        if size == 0 {
            return;
        }
        let mut start = offset;
        let mut end = offset + size;

        if let Some((prev_start, prev_node)) = self
            .by_offset
            .range(..=start)
            .next_back()
            .map(|(&s, &n)| (s, n))
            && prev_start + self.nodes[prev_node as usize].len == start
        {
            self.remove_block(prev_node);
            start = prev_start;
        }
        if let Some((next_start, next_node)) = self
            .by_offset
            .range(end..)
            .next()
            .map(|(&s, &n)| (s, n))
            && next_start == end
        {
            let next_len = self.nodes[next_node as usize].len;
            self.remove_block(next_node);
            end = next_start + next_len;
        }
        self.insert_block(start, end - start);
    }
}

#[inline]
fn tlsf_mapping_insert(size: u64) -> (usize, usize) {
    debug_assert!(size > 0);
    let fl = (63 - size.leading_zeros()) as usize;
    let sl = if fl < TLSF_SL_LOG2 {
        (size - (1u64 << fl)) as usize
    } else {
        ((size >> (fl - TLSF_SL_LOG2)) as usize) & (TLSF_SL_COUNT - 1)
    };
    (fl, sl)
}

#[inline]
fn tlsf_mapping_search_ceil(size: u64) -> Option<(usize, usize)> {
    if size == 0 {
        return Some((0, 0));
    }
    let fl = (63 - size.leading_zeros()) as usize;
    if fl <= TLSF_SL_LOG2 {
        return Some(tlsf_mapping_insert(size));
    }
    let round = (1u64 << (fl - TLSF_SL_LOG2)) - 1;
    let rounded = size.checked_add(round)?;
    Some(tlsf_mapping_insert(rounded))
}

#[inline]
fn next_tlsf_bin(fl: usize, sl: usize) -> Option<(usize, usize)> {
    if sl + 1 < TLSF_SL_COUNT {
        Some((fl, sl + 1))
    } else if fl + 1 < TLSF_FL_COUNT {
        Some((fl + 1, 0))
    } else {
        None
    }
}

#[inline]
fn checked_align_up(value: u64, align: u64) -> Option<u64> {
    if align <= 1 {
        return Some(value);
    }
    if align.is_power_of_two() {
        let mask = align - 1;
        value.checked_add(mask).map(|v| v & !mask)
    } else {
        value.div_ceil(align).checked_mul(align)
    }
}

#[inline]
fn fits_aligned(start: u64, len: u64, size: u64, align: u64) -> Option<u64> {
    let end = start.checked_add(len)?;
    let aligned = checked_align_up(start, align)?;
    let alloc_end = aligned.checked_add(size)?;
    (alloc_end <= end).then_some(aligned)
}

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

impl MemoryManager {
    pub fn new(device: Arc<VkDevice>) -> Self {
        let mem_props = unsafe {
            device
                .instance
                .instance
                .get_physical_device_memory_properties(device.instance.physical_device)
        };
        let rebar = detect_rebar_memory_type(&mem_props);
        let rebar_mem_type = rebar.map(|(idx, _)| idx);
        if let Some((mem_type, heap_bytes)) = rebar {
            tracing::info!(
                target: "larp_gpu_vk::memory",
                mem_type,
                heap_mib = heap_bytes >> 20,
                "ReBAR UploadCard active (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT >= 1 GiB)"
            );
        } else {
            tracing::info!(
                target: "larp_gpu_vk::memory",
                "ReBAR UploadCard unavailable (< 1 GiB or missing flags); falling back to Upload heap"
            );
        }
        Self {
            device,
            mem_props,
            rebar_mem_type,
            slabs: Mutex::new(SlabPoolInner {
                next_slab_id: 1,
                slabs: HashMap::new(),
                by_bucket: HashMap::new(),
            }),
            heaps: RwLock::new(HeapTableInner::new()),
            pool_card: [const { AtomicU64::new(0) }; MemoryPool::COUNT],
            pool_pc: [const { AtomicU64::new(0) }; MemoryPool::COUNT],
            streamed_heaps_bytes: AtomicU64::new(0),
            streamed_taken_bytes: AtomicU64::new(0),
            streamed_block_count: AtomicU64::new(0),
            streamed_pooled_bytes: AtomicU64::new(0),
        }
    }

    pub fn has_rebar_upload_card(&self) -> bool {
        self.rebar_mem_type.is_some()
    }

    pub fn rebar_memory_type(&self) -> Option<u32> {
        self.rebar_mem_type
    }

    pub fn allocate(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        req: vk::MemoryRequirements,
        need_bda: bool,
    ) -> BackendResult<AllocToken> {
        let size = req.size.max(1);
        let align = req.alignment.max(1);
        let (mem_type, host_visible) = self.select_memory_type(req.memory_type_bits, kind)?;
        let want_map = host_visible && wants_mapping(kind);

        if size > BUFFER_SLAB_SIZE / 2 {
            let (memory, mapped) = self.alloc_raw_memory(size, mem_type, need_bda, want_map)?;
            self.record_alloc(kind, pool, size);
            return Ok(AllocToken {
                memory,
                offset: 0,
                size,
                mapped,
                slab_id: None,
                pool,
                kind,
            });
        }

        let bucket_key = (mem_type, need_bda, want_map, BUCKET_GENERAL);
        let mut guard = self.slabs.lock().unwrap();
        let SlabPoolInner {
            by_bucket, slabs, ..
        } = &mut *guard;
        if let Some(ids) = by_bucket.get(&bucket_key) {
            for &slab_id in ids {
                if let Some(slab) = slabs.get_mut(&slab_id)
                    && let Some(offset) = slab.try_alloc(size, align)
                {
                    let mapped = slab.mapped.map(|p| unsafe { p.add(offset as usize) });
                    let memory = slab.memory;
                    drop(guard);
                    self.record_alloc(kind, pool, size);
                    return Ok(AllocToken {
                        memory,
                        offset,
                        size,
                        mapped,
                        slab_id: Some(slab_id),
                        pool,
                        kind,
                    });
                }
            }
        }
        drop(guard);

        let slab_size = BUFFER_SLAB_SIZE.max(align_up(size, align));
        let (memory, base_mapped) =
            self.alloc_raw_memory(slab_size, mem_type, need_bda, want_map)?;
        let mut slab = Slab::new(
            memory,
            slab_size,
            mem_type,
            base_mapped,
            need_bda,
            BUCKET_GENERAL,
        );
        let Some(offset) = slab.try_alloc(size, align) else {
            unsafe {
                if base_mapped.is_some() {
                    self.device.raw.unmap_memory(memory);
                }
                self.device.raw.free_memory(memory, None);
            }
            return Err(BackendError::OutOfMemory(
                "fresh slab allocation failed".into(),
            ));
        };
        let mapped = base_mapped.map(|p| unsafe { p.add(offset as usize) });

        let mut guard = self.slabs.lock().unwrap();
        let slab_id = guard.next_slab_id;
        guard.next_slab_id += 1;
        guard.slabs.insert(slab_id, slab);
        guard.by_bucket.entry(bucket_key).or_default().push(slab_id);
        drop(guard);

        self.record_alloc(kind, pool, size);
        Ok(AllocToken {
            memory,
            offset,
            size,
            mapped,
            slab_id: Some(slab_id),
            pool,
            kind,
        })
    }

    pub fn allocate_streamed_texture(
        &self,
        req: vk::MemoryRequirements,
        may_grow: bool,
    ) -> BackendResult<(AllocToken, StreamedAllocInfo)> {
        let size = req.size.max(1);
        let align = req.alignment.max(1);
        let (mem_type, _) = self.select_memory_type(req.memory_type_bits, MemoryKind::Card)?;

        if size > STREAMED_LARGE_BLOCK {
            let (memory, _) = self.alloc_raw_memory(size, mem_type, false, false)?;
            self.record_alloc(MemoryKind::Card, MemoryPool::Streamed, size);
            self.streamed_taken_bytes.fetch_add(size, Ordering::Relaxed);
            let token = AllocToken {
                memory,
                offset: 0,
                size,
                mapped: None,
                slab_id: None,
                pool: MemoryPool::Streamed,
                kind: MemoryKind::Card,
            };
            let info = StreamedAllocInfo {
                bytes: size,
                how: 3,
                saved: 0,
            };
            return Ok((token, info));
        }

        let small = size <= STREAMED_SMALL_THRESHOLD && align <= 4096;
        let (bucket, block_size) = if small {
            (BUCKET_STREAMED_SMALL, STREAMED_SMALL_BLOCK)
        } else {
            (BUCKET_STREAMED_LARGE, STREAMED_LARGE_BLOCK)
        };
        let saved = if small {
            (64u64 << 10).saturating_sub(size)
        } else {
            0
        };
        let bucket_key = (mem_type, false, false, bucket);

        let mut guard = self.slabs.lock().unwrap();
        let SlabPoolInner {
            by_bucket, slabs, ..
        } = &mut *guard;
        if let Some(ids) = by_bucket.get(&bucket_key) {
            for &slab_id in ids {
                if let Some(slab) = slabs.get_mut(&slab_id)
                    && let Some(offset) = slab.try_alloc(size, align)
                {
                    let memory = slab.memory;
                    drop(guard);
                    self.record_alloc(MemoryKind::Card, MemoryPool::Streamed, size);
                    self.streamed_taken_bytes.fetch_add(size, Ordering::Relaxed);
                    self.streamed_pooled_bytes
                        .fetch_add(size, Ordering::Relaxed);
                    let token = AllocToken {
                        memory,
                        offset,
                        size,
                        mapped: None,
                        slab_id: Some(slab_id),
                        pool: MemoryPool::Streamed,
                        kind: MemoryKind::Card,
                    };
                    let info = StreamedAllocInfo {
                        bytes: size,
                        how: if small { 2 } else { 0 },
                        saved,
                    };
                    return Ok((token, info));
                }
            }
        }
        drop(guard);

        let (memory, _) = self.alloc_raw_memory(block_size, mem_type, false, false)?;
        let mut slab = Slab::new(memory, block_size, mem_type, None, false, bucket);
        let Some(offset) = slab.try_alloc(size, align) else {
            unsafe {
                self.device.raw.free_memory(memory, None);
            }
            return Err(BackendError::OutOfMemory(
                "fresh streamed slab allocation failed".into(),
            ));
        };

        let mut guard = self.slabs.lock().unwrap();
        let slab_id = guard.next_slab_id;
        guard.next_slab_id += 1;
        guard.slabs.insert(slab_id, slab);
        guard.by_bucket.entry(bucket_key).or_default().push(slab_id);
        drop(guard);

        self.record_alloc(MemoryKind::Card, MemoryPool::Streamed, size);
        self.streamed_heaps_bytes
            .fetch_add(block_size, Ordering::Relaxed);
        self.streamed_block_count.fetch_add(1, Ordering::Relaxed);
        self.streamed_taken_bytes.fetch_add(size, Ordering::Relaxed);
        self.streamed_pooled_bytes
            .fetch_add(size, Ordering::Relaxed);

        let token = AllocToken {
            memory,
            offset,
            size,
            mapped: None,
            slab_id: Some(slab_id),
            pool: MemoryPool::Streamed,
            kind: MemoryKind::Card,
        };
        let how = if !may_grow {
            1
        } else if small {
            2
        } else {
            0
        };
        Ok((
            token,
            StreamedAllocInfo {
                bytes: size,
                how,
                saved,
            },
        ))
    }

    pub fn free(&self, token: AllocToken) {
        self.record_free(token.kind, token.pool, token.size);

        let Some(slab_id) = token.slab_id else {
            if token.pool == MemoryPool::Streamed {
                self.streamed_taken_bytes
                    .fetch_sub(token.size, Ordering::Relaxed);
            }
            unsafe {
                if token.mapped.is_some() {
                    self.device.raw.unmap_memory(token.memory);
                }
                self.device.raw.free_memory(token.memory, None);
            }
            return;
        };

        let mut evict: Option<(vk::DeviceMemory, bool, u64, bool)> = None;
        {
            let mut guard = self.slabs.lock().unwrap();
            let mut bucket_key = None;
            let mut is_streamed = false;
            if let Some(slab) = guard.slabs.get_mut(&slab_id) {
                slab.free_range(token.offset, token.size);
                is_streamed = slab.bucket != BUCKET_GENERAL;
                if slab.alloc_count == 0 {
                    bucket_key = Some((
                        slab.memory_type,
                        slab.bda,
                        slab.mapped.is_some(),
                        slab.bucket,
                    ));
                }
            }
            if is_streamed {
                self.streamed_taken_bytes
                    .fetch_sub(token.size, Ordering::Relaxed);
                self.streamed_pooled_bytes
                    .fetch_sub(token.size, Ordering::Relaxed);
            }
            if let Some(key) = bucket_key {
                // Keep one spare empty slab per bucket to avoid churn.
                let empty_count = guard
                    .by_bucket
                    .get(&key)
                    .map(|ids| {
                        ids.iter()
                            .filter(|&&id| guard.slabs.get(&id).is_some_and(|s| s.alloc_count == 0))
                            .count()
                    })
                    .unwrap_or(0);
                if empty_count > 1
                    && let Some(slab) = guard.slabs.remove(&slab_id)
                {
                    if let Some(ids) = guard.by_bucket.get_mut(&key) {
                        ids.retain(|&id| id != slab_id);
                    }
                    evict = Some((
                        slab.memory,
                        slab.mapped.is_some(),
                        slab.size,
                        slab.bucket != BUCKET_GENERAL,
                    ));
                }
            }
        }

        if let Some((memory, was_mapped, size, is_streamed)) = evict {
            if is_streamed {
                self.streamed_heaps_bytes.fetch_sub(size, Ordering::Relaxed);
                self.streamed_block_count.fetch_sub(1, Ordering::Relaxed);
            }
            unsafe {
                if was_mapped {
                    self.device.raw.unmap_memory(memory);
                }
                self.device.raw.free_memory(memory, None);
            }
        }
    }

    pub fn create_heap(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        _allow_textures: bool,
    ) -> BackendResult<HeapId> {
        let alloc_size = size.max(1);
        let (mem_type, host_visible) = self.select_memory_type(u32::MAX, kind)?;
        let want_map = host_visible && wants_mapping(kind);
        let (memory, mapped) = self.alloc_raw_memory(alloc_size, mem_type, true, want_map)?;
        self.record_alloc(kind, pool, alloc_size);
        let entry = HeapEntry {
            memory,
            size: alloc_size,
            kind,
            pool,
            mapped,
        };
        Ok(self.heaps.write().unwrap().insert(entry))
    }

    pub fn destroy_heap(&self, heap: HeapId) {
        let Some(entry) = self.heaps.write().unwrap().remove(heap) else {
            return;
        };
        self.record_free(entry.kind, entry.pool, entry.size);
        unsafe {
            if entry.mapped.is_some() {
                self.device.raw.unmap_memory(entry.memory);
            }
            self.device.raw.free_memory(entry.memory, None);
        }
    }

    pub fn get_heap(&self, heap: HeapId) -> Option<HeapEntry> {
        self.heaps.read().unwrap().get(heap)
    }

    pub fn video_memory_info(&self) -> Option<VideoMemoryInfo> {
        if !self.device.has_memory_budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe {
            self.device
                .instance
                .instance
                .get_physical_device_memory_properties2(
                    self.device.instance.physical_device,
                    &mut props2,
                );
        }
        let mem = props2.memory_properties;
        let mut info = VideoMemoryInfo::default();
        for i in 0..(mem.memory_heap_count as usize) {
            let heap = mem.memory_heaps[i];
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                info.local_budget = info.local_budget.saturating_add(budget.heap_budget[i]);
                info.local_usage = info.local_usage.saturating_add(budget.heap_usage[i]);
                info.local_avail_res = info.local_avail_res.saturating_add(heap.size);
            } else {
                info.non_local_budget = info.non_local_budget.saturating_add(budget.heap_budget[i]);
                info.non_local_usage = info.non_local_usage.saturating_add(budget.heap_usage[i]);
                info.non_local_avail_res = info.non_local_avail_res.saturating_add(heap.size);
            }
        }
        Some(info)
    }

    pub fn streamed_allocator_stats(&self) -> Option<StreamedStats> {
        Some(StreamedStats {
            heaps_bytes: self.streamed_heaps_bytes.load(Ordering::Relaxed),
            taken_bytes: self.streamed_taken_bytes.load(Ordering::Relaxed),
            block_count: self.streamed_block_count.load(Ordering::Relaxed),
            pooled_bytes: self.streamed_pooled_bytes.load(Ordering::Relaxed),
        })
    }

    pub fn queue_bind_sparse(
        &self,
        queue: QueueKind,
        ops: &[(vk::Buffer, u32, u32, Option<(vk::DeviceMemory, u32)>)],
        wait_fence: Option<(FenceHandle, u64)>,
        signal_fence: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        if ops.is_empty() && wait_fence.is_none() && signal_fence.is_none() {
            return Ok(());
        }
        if !self.device.has_sparse_buffer && !ops.is_empty() {
            return Err(BackendError::Unsupported(
                "sparse buffer residency not supported".into(),
            ));
        }

        let mut grouped: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)> = Vec::new();
        for &(buffer, tile_offset, tile_count, heap_opt) in ops {
            let (memory, memory_offset) = match heap_opt {
                Some((mem, heap_tile)) => (mem, u64::from(heap_tile) * SPARSE_TILE_BYTES),
                None => (vk::DeviceMemory::null(), 0),
            };
            let bind = vk::SparseMemoryBind {
                resource_offset: u64::from(tile_offset) * SPARSE_TILE_BYTES,
                size: u64::from(tile_count) * SPARSE_TILE_BYTES,
                memory,
                memory_offset,
                flags: vk::SparseMemoryBindFlags::empty(),
            };
            if let Some((_, list)) = grouped.iter_mut().find(|(b, _)| *b == buffer) {
                list.push(bind);
            } else {
                grouped.push((buffer, vec![bind]));
            }
        }

        let buffer_binds: Vec<vk::SparseBufferMemoryBindInfo<'_>> = grouped
            .iter()
            .map(|(buffer, binds)| {
                vk::SparseBufferMemoryBindInfo::default()
                    .buffer(*buffer)
                    .binds(binds)
            })
            .collect();

        let mut wait_sems = Vec::with_capacity(1);
        let mut wait_vals = Vec::with_capacity(1);
        if let Some((fence, val)) = wait_fence {
            let sem = self
                .device
                .fence_semaphore(fence)
                .ok_or(BackendError::InvalidHandle("fence"))?;
            wait_sems.push(sem);
            wait_vals.push(val);
        }

        let mut signal_sems = Vec::with_capacity(1);
        let mut signal_vals = Vec::with_capacity(1);
        if let Some((fence, val)) = signal_fence {
            let sem = self
                .device
                .fence_semaphore(fence)
                .ok_or(BackendError::InvalidHandle("fence"))?;
            signal_sems.push(sem);
            signal_vals.push(val);
        }

        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_vals)
            .signal_semaphore_values(&signal_vals);
        let mut bind_info = vk::BindSparseInfo::default()
            .wait_semaphores(&wait_sems)
            .signal_semaphores(&signal_sems)
            .buffer_binds(&buffer_binds);
        if !wait_vals.is_empty() || !signal_vals.is_empty() {
            bind_info = bind_info.push_next(&mut timeline_info);
        }

        let bind_queue = if queue == QueueKind::Copy && !self.device.copy_queue_supports_sparse {
            QueueKind::Graphics
        } else {
            queue
        };
        let vk_queue = self.device.queue(bind_queue).queue.lock().unwrap();
        unsafe {
            self.device
                .raw
                .queue_bind_sparse(*vk_queue, &[bind_info], vk::Fence::null())
                .map_err(|e| vk_err(e, "vkQueueBindSparse"))
        }
    }

    fn alloc_raw_memory(
        &self,
        size: u64,
        memory_type_index: u32,
        need_bda: bool,
        want_map: bool,
    ) -> BackendResult<(vk::DeviceMemory, Option<*mut u8>)> {
        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(memory_type_index);
        if need_bda {
            alloc_info = alloc_info.push_next(&mut flags_info);
        }

        let memory = unsafe {
            self.device
                .raw
                .allocate_memory(&alloc_info, None)
                .map_err(|e| vk_err(e, "vkAllocateMemory"))?
        };

        let mapped = if want_map {
            match unsafe {
                self.device
                    .raw
                    .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
            } {
                Ok(ptr) => Some(ptr.cast::<u8>()),
                Err(e) => {
                    unsafe {
                        self.device.raw.free_memory(memory, None);
                    }
                    return Err(vk_err(e, "vkMapMemory"));
                }
            }
        } else {
            None
        };

        Ok((memory, mapped))
    }

    fn select_memory_type(&self, type_bits: u32, kind: MemoryKind) -> BackendResult<(u32, bool)> {
        select_memory_type_from_props(&self.mem_props, self.rebar_mem_type, type_bits, kind)
    }

    fn record_alloc(&self, kind: MemoryKind, pool: MemoryPool, bytes: u64) {
        let table = if is_card_place(kind, self.rebar_mem_type.is_some()) {
            &self.pool_card
        } else {
            &self.pool_pc
        };
        table[pool as usize].fetch_add(bytes, Ordering::Relaxed);
    }

    fn record_free(&self, kind: MemoryKind, pool: MemoryPool, bytes: u64) {
        let table = if is_card_place(kind, self.rebar_mem_type.is_some()) {
            &self.pool_card
        } else {
            &self.pool_pc
        };
        table[pool as usize].fetch_sub(bytes, Ordering::Relaxed);
    }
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

fn select_memory_type_from_props(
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

#[cfg(test)]
mod tests {
    use super::*;

    struct RefAllocator {
        free_ranges: BTreeMap<u64, u64>,
    }

    impl RefAllocator {
        fn new(size: u64) -> Self {
            let mut free_ranges = BTreeMap::new();
            if size > 0 {
                free_ranges.insert(0, size);
            }
            Self { free_ranges }
        }

        fn try_alloc(&mut self, size: u64, align: u64) -> Option<u64> {
            let mut chosen = None;
            for (&start, &len) in &self.free_ranges {
                let aligned = checked_align_up(start, align)?;
                let end = start.checked_add(len)?;
                let alloc_end = aligned.checked_add(size)?;
                if alloc_end <= end {
                    chosen = Some((start, aligned, alloc_end, end));
                    break;
                }
            }
            let (start, aligned, alloc_end, end) = chosen?;
            self.free_ranges.remove(&start);
            if aligned > start {
                self.free_ranges.insert(start, aligned - start);
            }
            if alloc_end < end {
                self.free_ranges.insert(alloc_end, end - alloc_end);
            }
            Some(aligned)
        }

        fn free_range(&mut self, offset: u64, size: u64) {
            let mut start = offset;
            let mut end = offset + size;
            if let Some((prev_start, prev_len)) = self
                .free_ranges
                .range(..=start)
                .next_back()
                .map(|(&s, &l)| (s, l))
                && prev_start + prev_len == start
            {
                self.free_ranges.remove(&prev_start);
                start = prev_start;
            }
            if let Some((next_start, next_len)) = self
                .free_ranges
                .range(end..)
                .next()
                .map(|(&s, &l)| (s, l))
                && next_start == end
            {
                self.free_ranges.remove(&next_start);
                end = next_start + next_len;
            }
            self.free_ranges.insert(start, end - start);
        }
    }

    fn assert_tlsf_invariants(list: &TlsfFreeList, expected_free_bytes: u64) {
        let mut visited = 0usize;
        for fl in 0..TLSF_FL_COUNT {
            let fl_bit = (list.fl_bitmap & (1u64 << fl)) != 0;
            assert_eq!(fl_bit, list.sl_bitmaps[fl] != 0, "fl_bitmap mismatch at fl={fl}");
            for sl in 0..TLSF_SL_COUNT {
                let bin = fl * TLSF_SL_COUNT + sl;
                let sl_bit = (list.sl_bitmaps[fl] & (1u8 << sl)) != 0;
                assert_eq!(
                    sl_bit,
                    list.heads[bin] != NODE_NONE,
                    "sl_bitmap mismatch at ({fl},{sl})"
                );
                let mut prev = NODE_NONE;
                let mut cur = list.heads[bin];
                while cur != NODE_NONE {
                    let node = list.nodes[cur as usize];
                    assert_eq!(node.prev, prev);
                    assert_eq!(node.bin as usize, bin);
                    assert!(node.len > 0);
                    assert_eq!(tlsf_mapping_insert(node.len), (fl, sl));
                    assert_eq!(list.by_offset.get(&node.start), Some(&cur));
                    visited += 1;
                    prev = cur;
                    cur = node.next;
                }
            }
        }
        assert_eq!(visited, list.by_offset.len());

        let mut total_free = 0u64;
        let mut prev_end: Option<u64> = None;
        for (&start, &node_idx) in &list.by_offset {
            let node = list.nodes[node_idx as usize];
            assert_eq!(node.start, start);
            if let Some(pe) = prev_end {
                assert!(pe < start, "uncoalesced or overlapping free ranges: {pe} vs {start}");
            }
            prev_end = Some(start + node.len);
            total_free += node.len;
        }
        assert_eq!(total_free, expected_free_bytes);
    }

    fn next_rng(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn tlsf_alignment_padding_and_front_back_splitting() {
        let mut slab = Slab::new(vk::DeviceMemory::null(), 4096, 0, None, false, BUCKET_GENERAL);
        assert_eq!(slab.try_alloc(17, 1), Some(0));
        assert_eq!(slab.try_alloc(64, 256), Some(256));
        assert_tlsf_invariants(&slab.free_list, 4096 - 17 - 64);

        // Front alignment remainder [17, 256) (len 239) must be reusable.
        assert_eq!(slab.try_alloc(200, 1), Some(17));
        assert_tlsf_invariants(&slab.free_list, 4096 - 17 - 64 - 200);

        let non_pow2 = slab.try_alloc(100, 192).expect("non-pow2 alignment fit");
        assert_eq!(non_pow2 % 192, 0);
        assert_tlsf_invariants(&slab.free_list, 4096 - 17 - 64 - 200 - 100);

        // Exact-size slab with large alignment must fit at offset 0.
        let mut exact = Slab::new(
            vk::DeviceMemory::null(),
            65536,
            0,
            None,
            false,
            BUCKET_GENERAL,
        );
        assert_eq!(exact.try_alloc(65536, 65536), Some(0));
        assert_eq!(exact.try_alloc(1, 1), None);
        assert_tlsf_invariants(&exact.free_list, 0);
        exact.free_range(0, 65536);
        assert_tlsf_invariants(&exact.free_list, 65536);
    }

    #[test]
    fn tlsf_coalescing_prev_next_and_both_neighbors() {
        let mut slab = Slab::new(vk::DeviceMemory::null(), 1024, 0, None, false, BUCKET_GENERAL);
        let a = slab.try_alloc(256, 256).unwrap();
        let b = slab.try_alloc(256, 256).unwrap();
        let c = slab.try_alloc(256, 256).unwrap();
        let d = slab.try_alloc(256, 256).unwrap();
        assert_eq!([a, b, c, d], [0, 256, 512, 768]);
        assert_tlsf_invariants(&slab.free_list, 0);

        // Free A then B (coalesce prev).
        slab.free_range(a, 256);
        slab.free_range(b, 256);
        assert_eq!(slab.free_list.by_offset.len(), 1);
        assert_tlsf_invariants(&slab.free_list, 512);

        // Re-alloc A and B, free D then C (coalesce next).
        assert_eq!(slab.try_alloc(256, 256), Some(0));
        assert_eq!(slab.try_alloc(256, 256), Some(256));
        slab.free_range(d, 256);
        slab.free_range(c, 256);
        assert_eq!(slab.free_list.by_offset.len(), 1);
        assert_tlsf_invariants(&slab.free_list, 512);

        // Re-alloc C and D, free A and C then B (coalesce both neighbors).
        assert_eq!(slab.try_alloc(256, 256), Some(512));
        assert_eq!(slab.try_alloc(256, 256), Some(768));
        slab.free_range(a, 256);
        slab.free_range(c, 256);
        assert_eq!(slab.free_list.by_offset.len(), 2);
        slab.free_range(b, 256);
        assert_eq!(slab.free_list.by_offset.len(), 1);
        assert_tlsf_invariants(&slab.free_list, 768);
        slab.free_range(d, 256);
        assert_eq!(slab.free_list.by_offset.len(), 1);
        assert_eq!(slab.alloc_count, 0);
        assert_eq!(slab.used_bytes, 0);
        assert_tlsf_invariants(&slab.free_list, 1024);
    }

    #[test]
    fn tlsf_reuse_after_fragmentation_and_exact_aligned_hole() {
        let mut list = TlsfFreeList::new(128 * 4096);
        let mut offs = Vec::new();
        for _ in 0..128 {
            offs.push(list.try_alloc(4096, 4096).unwrap());
        }
        assert_eq!(list.try_alloc(1, 1), None);
        for i in (0..128).step_by(2) {
            list.free_range(offs[i], 4096);
        }
        assert_tlsf_invariants(&list, 64 * 4096);
        let mut reused = Vec::new();
        for _ in 0..64 {
            reused.push(list.try_alloc(4096, 4096).expect("reuse 4 KiB hole"));
        }
        assert_eq!(list.try_alloc(1, 1), None);
        for i in (1..128).step_by(2) {
            list.free_range(offs[i], 4096);
        }
        for o in reused {
            list.free_range(o, 4096);
        }
        assert_eq!(list.by_offset.len(), 1);
        assert_tlsf_invariants(&list, 128 * 4096);

        // Exact-aligned hole fallback when head of bin is unaligned and no larger bin exists.
        let mut hole = TlsfFreeList::new(4 * 65536);
        let b0 = hole.try_alloc(65536, 65536).unwrap();
        let b1 = hole.try_alloc(65536, 65536).unwrap();
        let pad = hole.try_alloc(1, 1).unwrap();
        let b2 = hole.try_alloc(65536, 1).unwrap();
        let tail_sz = 4 * 65536 - (b2 + 65536);
        let tail = hole.try_alloc(tail_sz, 1).unwrap();
        assert_eq!([b0, b1, pad, b2], [0, 65536, 131072, 131073]);
        assert_eq!(tail, 196609);
        hole.free_range(b1, 65536);
        hole.free_range(b2, 65536);
        assert_eq!(hole.try_alloc(65536, 131072), None);
        assert_eq!(hole.try_alloc(65536, 65536), Some(65536));
        assert_tlsf_invariants(&hole, 65536);
    }

    #[test]
    fn tlsf_o1_bin_selection_small_and_huge_sizes() {
        let bin_min_size = |fl: usize, sl: usize| -> u64 {
            if fl < TLSF_SL_LOG2 {
                (1u64 << fl) + sl as u64
            } else {
                (1u64 << fl) + (sl as u64) * (1u64 << (fl - TLSF_SL_LOG2))
            }
        };
        let mut samples: Vec<u64> = (1..=64).collect();
        samples.extend([
            127,
            128,
            129,
            255,
            256,
            4095,
            4096,
            65535,
            65536,
            1 << 20,
            (1 << 20) + 1,
            BUFFER_SLAB_SIZE,
            1u64 << 32,
            (1u64 << 40) + 777,
            (1u64 << 62) + 12345,
            u64::MAX - (1u64 << 60) + 1,
        ]);
        for s in samples {
            let (fl, sl) = tlsf_mapping_insert(s);
            assert!(bin_min_size(fl, sl) <= s, "insert bin min > s for {s}");
            if let Some((cfl, csl)) = tlsf_mapping_search_ceil(s) {
                assert!(
                    bin_min_size(cfl, csl) >= s,
                    "ceil bin min < s for {s}: ({cfl},{csl})"
                );
            }
        }
        assert_eq!(tlsf_mapping_search_ceil(u64::MAX), None);

        let huge_cap = 16u64 << 30;
        let mut huge = TlsfFreeList::new(huge_cap);
        let a = huge.try_alloc(16, 16).unwrap();
        let b = huge.try_alloc(4 << 30, 1 << 20).unwrap();
        let c = huge.try_alloc(8 << 30, 1 << 20).unwrap();
        let d = huge.try_alloc(4096, 4096).unwrap();
        assert_eq!(b % (1 << 20), 0);
        assert_eq!(c % (1 << 20), 0);
        huge.free_range(c, 8 << 30);
        huge.free_range(a, 16);
        huge.free_range(d, 4096);
        huge.free_range(b, 4 << 30);
        assert_eq!(huge.by_offset.len(), 1);
        assert_tlsf_invariants(&huge, huge_cap);
    }

    #[test]
    fn tlsf_stress_parity_against_reference_allocator() {
        const CAP: u64 = 16 << 20;
        const ALIGNS: [u64; 7] = [1, 4, 16, 64, 256, 4096, 65536];
        let mut tlsf = TlsfFreeList::new(CAP);
        let mut ref_alloc = RefAllocator::new(CAP);
        let mut tlsf_live: BTreeMap<u64, u64> = BTreeMap::new();
        let mut tlsf_vec: Vec<(u64, u64)> = Vec::new();
        let mut ref_vec: Vec<(u64, u64)> = Vec::new();
        let mut tlsf_used = 0u64;
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;

        for step in 0..4000u32 {
            let do_free = !tlsf_vec.is_empty() && (next_rng(&mut rng) % 100) < 42;
            if do_free {
                let idx = (next_rng(&mut rng) as usize) % tlsf_vec.len();
                let (off, sz) = tlsf_vec.swap_remove(idx);
                tlsf_live.remove(&off);
                tlsf.free_range(off, sz);
                tlsf_used -= sz;
                if !ref_vec.is_empty() {
                    let ridx = idx % ref_vec.len();
                    let (roff, rsz) = ref_vec.swap_remove(ridx);
                    ref_alloc.free_range(roff, rsz);
                }
            } else {
                let align = ALIGNS[(next_rng(&mut rng) as usize) % ALIGNS.len()];
                let exp = (next_rng(&mut rng) % 18) as u32;
                let size = ((next_rng(&mut rng) % ((1u64 << exp).max(1))) + 1).min(256 << 10);
                if let Some(off) = tlsf.try_alloc(size, align) {
                    assert_eq!(off % align, 0);
                    assert!(off + size <= CAP);
                    if let Some((&p_off, &p_sz)) = tlsf_live.range(..=off).next_back() {
                        assert!(p_off + p_sz <= off, "overlap with prev alloc");
                    }
                    if let Some((&n_off, _)) = tlsf_live.range(off..).next() {
                        assert!(off + size <= n_off, "overlap with next alloc");
                    }
                    tlsf_live.insert(off, size);
                    tlsf_vec.push((off, size));
                    tlsf_used += size;
                } else {
                    // Verify zero false negatives: no free range in TLSF could satisfy (size, align).
                    for (&start, &node_idx) in &tlsf.by_offset {
                        let len = tlsf.nodes[node_idx as usize].len;
                        assert_eq!(
                            fits_aligned(start, len, size, align),
                            None,
                            "TLSF missed valid free range [{start}, + {len}) for size={size} align={align}"
                        );
                    }
                }
                if let Some(roff) = ref_alloc.try_alloc(size, align) {
                    assert_eq!(roff % align, 0);
                    ref_vec.push((roff, size));
                }
            }
            if step % 200 == 0 {
                assert_tlsf_invariants(&tlsf, CAP - tlsf_used);
            }
        }
        for (off, sz) in tlsf_vec {
            tlsf.free_range(off, sz);
        }
        for (off, sz) in ref_vec {
            ref_alloc.free_range(off, sz);
        }
        assert_eq!(tlsf.by_offset.len(), 1);
        assert_tlsf_invariants(&tlsf, CAP);
        assert_eq!(ref_alloc.free_ranges.len(), 1);
        assert_eq!(ref_alloc.free_ranges.get(&0), Some(&CAP));
    }

    #[test]
    fn rebar_upload_card_detection_selection_and_accounting() {
        use vk::MemoryPropertyFlags as F;
        let make_props = |heaps: &[(u64, vk::MemoryHeapFlags)], types: &[(F, u32)]| {
            let mut props = vk::PhysicalDeviceMemoryProperties {
                memory_heap_count: heaps.len() as u32,
                memory_type_count: types.len() as u32,
                ..Default::default()
            };
            for (i, &(size, flags)) in heaps.iter().enumerate() {
                props.memory_heaps[i] = vk::MemoryHeap::default().size(size).flags(flags);
            }
            for (i, &(flags, heap_index)) in types.iter().enumerate() {
                props.memory_types[i] = vk::MemoryType::default()
                    .property_flags(flags)
                    .heap_index(heap_index);
            }
            props
        };

        // 256 MiB BAR must NOT qualify as ReBAR UploadCard even if listed before system RAM.
        let small_bar = make_props(
            &[
                (16u64 << 30, vk::MemoryHeapFlags::DEVICE_LOCAL),
                (256u64 << 20, vk::MemoryHeapFlags::DEVICE_LOCAL),
                (32u64 << 30, vk::MemoryHeapFlags::empty()),
            ],
            &[
                (F::DEVICE_LOCAL, 0),
                (F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, 1),
                (F::HOST_VISIBLE | F::HOST_COHERENT, 2),
            ],
        );
        assert_eq!(detect_rebar_memory_type(&small_bar), None);
        assert_eq!(
            select_memory_type_from_props(&small_bar, None, u32::MAX, MemoryKind::UploadCard)
                .unwrap(),
            (2, true)
        );
        assert!(wants_mapping(MemoryKind::UploadCard));
        assert!(!is_card_place(MemoryKind::UploadCard, false));

        // Exact 1 GiB threshold boundary.
        let just_below = make_props(
            &[(REBAR_MIN_HEAP_BYTES - 1, vk::MemoryHeapFlags::DEVICE_LOCAL)],
            &[(F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, 0)],
        );
        assert_eq!(detect_rebar_memory_type(&just_below), None);
        let exact_1g = make_props(
            &[(REBAR_MIN_HEAP_BYTES, vk::MemoryHeapFlags::DEVICE_LOCAL)],
            &[(F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, 0)],
        );
        assert_eq!(
            detect_rebar_memory_type(&exact_1g),
            Some((0, REBAR_MIN_HEAP_BYTES))
        );

        // Full ReBAR prefers uncached DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT and falls back when type_bits excludes it.
        let full_rebar = make_props(
            &[
                (16u64 << 30, vk::MemoryHeapFlags::DEVICE_LOCAL),
                (32u64 << 30, vk::MemoryHeapFlags::empty()),
            ],
            &[
                (F::DEVICE_LOCAL, 0),
                (F::HOST_VISIBLE | F::HOST_COHERENT, 1),
                (
                    F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
                    0,
                ),
                (F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, 0),
            ],
        );
        let rebar = detect_rebar_memory_type(&full_rebar);
        assert_eq!(rebar, Some((3, 16u64 << 30)));
        assert_eq!(
            select_memory_type_from_props(
                &full_rebar,
                Some(3),
                u32::MAX,
                MemoryKind::UploadCard
            )
            .unwrap(),
            (3, true)
        );
        assert_eq!(
            select_memory_type_from_props(
                &full_rebar,
                Some(3),
                0b0111,
                MemoryKind::UploadCard
            )
            .unwrap(),
            (1, true)
        );
        assert!(is_card_place(MemoryKind::UploadCard, true));

        let base = F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT;
        let only_forbidden = make_props(
            &[(16u64 << 30, vk::MemoryHeapFlags::DEVICE_LOCAL)],
            &[
                (base | F::PROTECTED, 0),
                (base | F::DEVICE_UNCACHED_AMD, 0),
                (base | F::DEVICE_COHERENT_AMD, 0),
                (base | F::LAZILY_ALLOCATED, 0),
            ],
        );
        assert_eq!(detect_rebar_memory_type(&only_forbidden), None);

        let skip_forbidden = make_props(
            &[
                (32u64 << 30, vk::MemoryHeapFlags::DEVICE_LOCAL),
                (16u64 << 30, vk::MemoryHeapFlags::DEVICE_LOCAL),
            ],
            &[
                (base | F::PROTECTED, 0),
                (base | F::DEVICE_UNCACHED_AMD, 0),
                (base | F::DEVICE_COHERENT_AMD, 0),
                (base | F::LAZILY_ALLOCATED, 0),
                (base | F::HOST_CACHED, 1),
            ],
        );
        assert_eq!(
            detect_rebar_memory_type(&skip_forbidden),
            Some((4, 16u64 << 30))
        );
    }
}

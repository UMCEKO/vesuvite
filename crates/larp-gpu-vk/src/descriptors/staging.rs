use ash::vk;
use larp_gpu_abi::{BackendError, BackendResult, MemoryKind};

use super::helpers::vk_err;
use crate::device::VkDevice;
use crate::memory::{align_up, select_memory_type_from_props};

pub(crate) const STAGING_ALIGN: u64 = 256;
pub(crate) const MIN_STAGING_BLOCK_BYTES: u64 = 4 * 1024 * 1024;
pub(crate) const MAX_KEEP_STAGING_BLOCK_BYTES: u64 = 8 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StagingAlloc {
    pub block_idx: usize,
    pub offset: u64,
    pub len: u64,
    pub prev_cursor: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StagingBlockMeta {
    pub size: u64,
    pub cursor: u64,
    pub busy_until_seq: u64,
}

pub(crate) fn block_size_for(need: u64) -> u64 {
    let floor = need.max(MIN_STAGING_BLOCK_BYTES);
    floor.checked_next_power_of_two().unwrap_or(floor)
}

// Sequence numbers passed to `commit` must be non-zero; `busy_until_seq == 0` marks a block with an uncommitted allocation.
pub(crate) struct StagingPlan {
    blocks: Vec<StagingBlockMeta>,
}

impl StagingPlan {
    pub(crate) fn new() -> Self {
        Self { blocks: Vec::new() }
    }

    pub(crate) fn block_count(&self) -> usize {
        self.blocks.len()
    }

    #[cfg(test)]
    pub(crate) fn total_bytes(&self) -> u64 {
        self.blocks.iter().map(|b| b.size).sum()
    }

    pub(crate) fn blocks(&self) -> &[StagingBlockMeta] {
        &self.blocks
    }

    pub(crate) fn retire(&mut self, completed_seq: u64) {
        for b in &mut self.blocks {
            if b.cursor > 0 && b.busy_until_seq != 0 && b.busy_until_seq <= completed_seq {
                b.cursor = 0;
                b.busy_until_seq = 0;
            }
        }
    }

    pub(crate) fn try_alloc(
        &mut self,
        need: u64,
        align: u64,
        completed_seq: u64,
    ) -> Option<StagingAlloc> {
        self.retire(completed_seq);
        let align = align.max(1);
        for (block_idx, b) in self.blocks.iter_mut().enumerate() {
            let Some(offset) = b.cursor.checked_next_multiple_of(align) else {
                continue;
            };
            let Some(end) = offset.checked_add(need) else {
                continue;
            };
            if end > b.size {
                continue;
            }
            let prev_cursor = b.cursor;
            b.cursor = end;
            return Some(StagingAlloc {
                block_idx,
                offset,
                len: need,
                prev_cursor,
            });
        }
        None
    }

    pub(crate) fn push_block(&mut self, size: u64) -> usize {
        self.blocks.push(StagingBlockMeta {
            size,
            cursor: 0,
            busy_until_seq: 0,
        });
        self.blocks.len() - 1
    }

    pub(crate) fn commit(&mut self, alloc: StagingAlloc, seq: u64) {
        debug_assert!(seq != 0, "staging commit seq must be non-zero");
        let b = &mut self.blocks[alloc.block_idx];
        b.busy_until_seq = b.busy_until_seq.max(seq);
    }

    pub(crate) fn rollback(&mut self, alloc: StagingAlloc) {
        self.blocks[alloc.block_idx].cursor = alloc.prev_cursor;
    }

    // `on_remove(idx)` fires once per removed block, highest index first, after `Vec::remove(idx)`.
    pub(crate) fn trim_idle<F: FnMut(usize)>(
        &mut self,
        completed_seq: u64,
        max_keep_bytes: u64,
        mut on_remove: F,
    ) {
        for idx in (0..self.blocks.len()).rev() {
            let b = self.blocks[idx];
            if b.cursor == 0 && b.busy_until_seq <= completed_seq && b.size > max_keep_bytes {
                self.blocks.remove(idx);
                on_remove(idx);
            }
        }
    }
}

struct StagingBlock {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
}

// SAFETY: the mapped pointer is only dereferenced by the owner of the ring.
unsafe impl Send for StagingBlock {}

fn alloc_vk_block(device: &VkDevice, size: u64) -> BackendResult<StagingBlock> {
    let raw = &device.raw;
    let families = device.buffer_sharing_families();
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC);
    let info = match families.as_ref() {
        Some(f) => info
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(f),
        None => info.sharing_mode(vk::SharingMode::EXCLUSIVE),
    };
    let buffer = unsafe { raw.create_buffer(&info, None) }
        .map_err(|e| vk_err("vkCreateBuffer(set0 staging)", e))?;
    let free_buffer = |e: BackendError| {
        unsafe { raw.destroy_buffer(buffer, None) };
        e
    };
    let req = unsafe { raw.get_buffer_memory_requirements(buffer) };
    let inst = &device.instance;
    let props = unsafe {
        inst.instance
            .get_physical_device_memory_properties(inst.physical_device)
    };
    let (type_index, _) =
        select_memory_type_from_props(&props, None, req.memory_type_bits, MemoryKind::Upload)
            .map_err(free_buffer)?;
    let coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    if !props.memory_types[type_index as usize]
        .property_flags
        .contains(coherent)
    {
        return Err(free_buffer(BackendError::Unsupported(format!(
            "set0 staging needs a HOST_VISIBLE|HOST_COHERENT memory type (bits 0x{:x})",
            req.memory_type_bits
        ))));
    }
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(type_index);
    let memory = unsafe { raw.allocate_memory(&alloc, None) }
        .map_err(|e| free_buffer(vk_err("vkAllocateMemory(set0 staging)", e)))?;
    let mapped = unsafe {
        raw.bind_buffer_memory(buffer, memory, 0)
            .and_then(|()| raw.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()))
    };
    match mapped {
        Ok(ptr) => Ok(StagingBlock {
            buffer,
            memory,
            ptr: ptr.cast(),
        }),
        Err(e) => {
            unsafe { raw.free_memory(memory, None) };
            Err(free_buffer(vk_err("bind/map set0 staging", e)))
        }
    }
}

fn destroy_vk_block(device: &VkDevice, block: StagingBlock) {
    let raw = &device.raw;
    unsafe {
        raw.unmap_memory(block.memory);
        raw.free_memory(block.memory, None);
        raw.destroy_buffer(block.buffer, None);
    }
}

pub(crate) struct StagingRing {
    plan: StagingPlan,
    vk_blocks: Vec<StagingBlock>,
    grows: u64,
}

impl StagingRing {
    pub(crate) fn new() -> Self {
        Self {
            plan: StagingPlan::new(),
            vk_blocks: Vec::new(),
            grows: 0,
        }
    }

    pub(crate) fn retire_and_trim(&mut self, device: &VkDevice, completed_seq: u64) {
        self.plan.retire(completed_seq);
        let vk_blocks = &mut self.vk_blocks;
        self.plan
            .trim_idle(completed_seq, MAX_KEEP_STAGING_BLOCK_BYTES, |idx| {
                destroy_vk_block(device, vk_blocks.remove(idx));
            });
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        device: &VkDevice,
        need: u64,
        completed_seq: u64,
    ) -> BackendResult<()> {
        self.retire_and_trim(device, completed_seq);
        let fits = self.plan.blocks().iter().any(|b| {
            align_up(b.cursor, STAGING_ALIGN)
                .checked_add(need)
                .is_some_and(|end| end <= b.size)
        });
        if fits {
            return Ok(());
        }
        self.grow_for(device, need)
    }

    pub(crate) fn try_alloc_existing(
        &mut self,
        need: u64,
        completed_seq: u64,
    ) -> Option<(StagingAlloc, vk::Buffer, *mut u8)> {
        let alloc = self.plan.try_alloc(need, STAGING_ALIGN, completed_seq)?;
        let block = &self.vk_blocks[alloc.block_idx];
        // SAFETY: the plan guarantees offset + len <= block size, which the mapping covers.
        let ptr = unsafe { block.ptr.add(alloc.offset as usize) };
        Some((alloc, block.buffer, ptr))
    }

    pub(crate) fn grow_for(&mut self, device: &VkDevice, need: u64) -> BackendResult<()> {
        let size = block_size_for(need);
        let block = alloc_vk_block(device, size)?;
        self.vk_blocks.push(block);
        self.plan.push_block(size);
        self.grows += 1;
        Ok(())
    }

    pub(crate) fn commit(&mut self, alloc: StagingAlloc, seq: u64) {
        self.plan.commit(alloc, seq);
    }

    pub(crate) fn rollback(&mut self, alloc: StagingAlloc) {
        self.plan.rollback(alloc);
    }

    pub(crate) fn block_count(&self) -> u64 {
        self.plan.block_count() as u64
    }

    pub(crate) fn grows(&self) -> u64 {
        self.grows
    }

    pub(crate) fn destroy(&mut self, device: &VkDevice) {
        for block in self.vk_blocks.drain(..) {
            destroy_vk_block(device, block);
        }
        self.plan = StagingPlan::new();
    }
}

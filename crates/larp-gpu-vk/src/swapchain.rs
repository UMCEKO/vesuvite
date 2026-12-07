use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use ash::vk::{self, Handle as _};
use larp_gpu_abi::{
    BackendError, BackendResult, DxgiFormat, FenceHandle, ImageId, MemoryPool, PresentStatus,
    QueueKind, ResourceDesc, SampleDesc, SwapchainHandle,
};

use super::device::VkDevice;
use super::instance::WindowSurfaceDesc;
use super::resource::{ResourceStore, dxgi_to_vk_format};

mod helpers;
mod manager;

const SWAPCHAIN_MIN_IMAGES: u32 = 3;
const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
const D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;

struct SwapchainEntry {
    vk_swapchain: Option<vk::SwapchainKHR>,
    images: Vec<ImageId>,
    acquire_sems: Vec<vk::Semaphore>,
    acquire_slot_vals: Vec<u64>,
    acquire_slot_pending: Vec<bool>,
    image_acquire_seq: Vec<Option<u64>>,
    present_sems: Vec<vk::Semaphore>,
    present_fences: Vec<vk::Fence>,
    frame_slot: usize,
    width: u32,
    height: u32,
    fullscreen: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct PendingAcquire {
    swapchain: SwapchainHandle,
    slot: usize,
    image_index: u32,
    sem: vk::Semaphore,
}

pub struct GraphicsAcquireSync<'a> {
    _guard: MutexGuard<'a, ()>,
    pending: Vec<(PendingAcquire, u64, Option<u64>)>,
    pub bin_waits: Vec<(vk::Semaphore, vk::PipelineStageFlags2)>,
    pub timeline_wait: Option<(FenceHandle, u64)>,
    pub timeline_signal: Option<(FenceHandle, u64)>,
}

struct SwapchainState {
    table: SlotTable<SwapchainEntry>,
    pending_acquires: Vec<PendingAcquire>,
    next_seq: u64,
}

impl SwapchainState {
    fn new() -> Self {
        Self {
            table: SlotTable::new(),
            pending_acquires: Vec::new(),
            next_seq: 1,
        }
    }

    fn has_active_sync(&self) -> bool {
        !self.pending_acquires.is_empty()
            || self
                .table
                .values()
                .any(|e| e.image_acquire_seq.iter().any(Option::is_some))
    }

    fn max_active_image_seq(&self) -> Option<u64> {
        self.table
            .values()
            .flat_map(|e| e.image_acquire_seq.iter().copied().flatten())
            .max()
    }

    fn clear_swapchain_sync(&mut self, swapchain: SwapchainHandle) {
        self.pending_acquires.retain(|p| p.swapchain != swapchain);
        if let Some(entry) = self.table.get_mut(swapchain.index(), swapchain.generation()) {
            entry.acquire_slot_pending.fill(false);
            entry.image_acquire_seq.fill(None);
        }
    }

    fn take_graphics_sync(
        &mut self,
        acquire_timeline: FenceHandle,
    ) -> Option<(
        Vec<(PendingAcquire, u64, Option<u64>)>,
        Vec<(vk::Semaphore, vk::PipelineStageFlags2)>,
        Option<(FenceHandle, u64)>,
        Option<(FenceHandle, u64)>,
    )> {
        let prior_wait_seq = self.max_active_image_seq();
        if !self.pending_acquires.is_empty() {
            let drained = std::mem::take(&mut self.pending_acquires);
            let seq = self.next_seq;
            self.next_seq = self.next_seq.saturating_add(1);
            let mut rollback = Vec::with_capacity(drained.len());
            let mut bin_waits = Vec::with_capacity(drained.len());
            for p in drained {
                let (prev_val, prev_img_seq) =
                    if let Some(entry) = self.table.get_mut(p.swapchain.index(), p.swapchain.generation()) {
                        let pv = entry.acquire_slot_vals.get(p.slot).copied().unwrap_or(0);
                        if let Some(slot_val) = entry.acquire_slot_vals.get_mut(p.slot) {
                            *slot_val = seq;
                        }
                        if let Some(slot_pend) = entry.acquire_slot_pending.get_mut(p.slot) {
                            *slot_pend = false;
                        }
                        let pis = entry
                            .image_acquire_seq
                            .get_mut(p.image_index as usize)
                            .and_then(|cell| cell.replace(seq));
                        (pv, pis)
                    } else {
                        (0, None)
                    };
                rollback.push((p, prev_val, prev_img_seq));
                bin_waits.push((p.sem, vk::PipelineStageFlags2::ALL_COMMANDS));
            }
            let timeline_wait = prior_wait_seq.map(|v| (acquire_timeline, v));
            let timeline_signal = Some((acquire_timeline, seq));
            return Some((rollback, bin_waits, timeline_wait, timeline_signal));
        }
        prior_wait_seq.map(|v| (Vec::new(), Vec::new(), Some((acquire_timeline, v)), None))
    }

    fn restore_graphics_sync(&mut self, rollback: Vec<(PendingAcquire, u64, Option<u64>)>) {
        for (p, prev_val, prev_img_seq) in rollback {
            if let Some(entry) = self.table.get_mut(p.swapchain.index(), p.swapchain.generation()) {
                if let Some(slot_val) = entry.acquire_slot_vals.get_mut(p.slot) {
                    *slot_val = prev_val;
                }
                if let Some(slot_pend) = entry.acquire_slot_pending.get_mut(p.slot) {
                    *slot_pend = true;
                }
                if let Some(img_seq) = entry.image_acquire_seq.get_mut(p.image_index as usize) {
                    *img_seq = prev_img_seq;
                }
                self.pending_acquires.push(p);
            }
        }
    }

    fn take_present_sync(
        &mut self,
        swapchain: SwapchainHandle,
        image_index: u32,
    ) -> (
        Vec<(PendingAcquire, u64)>,
        Option<u64>,
        Option<u64>,
    ) {
        let mut drained = Vec::new();
        let mut i = 0;
        while i < self.pending_acquires.len() {
            let p = self.pending_acquires[i];
            if p.swapchain == swapchain && p.image_index == image_index {
                drained.push(self.pending_acquires.remove(i));
            } else {
                i += 1;
            }
        }
        let mut rollback = Vec::with_capacity(drained.len());
        let pending_signal_seq = if !drained.is_empty() {
            let seq = self.next_seq;
            self.next_seq = self.next_seq.saturating_add(1);
            for p in drained {
                let prev_val = if let Some(entry) =
                    self.table.get_mut(p.swapchain.index(), p.swapchain.generation())
                {
                    let pv = entry.acquire_slot_vals.get(p.slot).copied().unwrap_or(0);
                    if let Some(slot_val) = entry.acquire_slot_vals.get_mut(p.slot) {
                        *slot_val = seq;
                    }
                    if let Some(slot_pend) = entry.acquire_slot_pending.get_mut(p.slot) {
                        *slot_pend = false;
                    }
                    pv
                } else {
                    0
                };
                rollback.push((p, prev_val));
            }
            Some(seq)
        } else {
            None
        };
        let img_wait_seq = self
            .table
            .get_mut(swapchain.index(), swapchain.generation())
            .and_then(|entry| entry.image_acquire_seq.get_mut(image_index as usize))
            .and_then(Option::take);
        (rollback, img_wait_seq, pending_signal_seq)
    }

    fn restore_present_sync(
        &mut self,
        swapchain: SwapchainHandle,
        image_index: u32,
        rollback: Vec<(PendingAcquire, u64)>,
        img_wait_seq: Option<u64>,
    ) {
        if let Some(entry) = self.table.get_mut(swapchain.index(), swapchain.generation()) {
            if let Some(slot_seq) = entry.image_acquire_seq.get_mut(image_index as usize) {
                *slot_seq = img_wait_seq;
            }
            for (p, prev_val) in rollback {
                if let Some(slot_val) = entry.acquire_slot_vals.get_mut(p.slot) {
                    *slot_val = prev_val;
                }
                if let Some(slot_pend) = entry.acquire_slot_pending.get_mut(p.slot) {
                    *slot_pend = true;
                }
                self.pending_acquires.push(p);
            }
        }
    }
}

struct SlotTable<T> {
    slots: Vec<(u32, Option<T>)>,
    free: Vec<u32>,
}

impl<T> SlotTable<T> {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
        }
    }

    fn insert(&mut self, value: T) -> (u32, u32) {
        if let Some(index) = self.free.pop() {
            let slot = &mut self.slots[index as usize];
            slot.0 = slot.0.wrapping_add(1).max(1);
            slot.1 = Some(value);
            (index, slot.0)
        } else {
            let index = self.slots.len() as u32;
            self.slots.push((1, Some(value)));
            (index, 1)
        }
    }

    fn get(&self, index: u32, generation: u32) -> Option<&T> {
        let (slot_gen, entry) = self.slots.get(index as usize)?;
        if *slot_gen == generation {
            entry.as_ref()
        } else {
            None
        }
    }

    fn get_mut(&mut self, index: u32, generation: u32) -> Option<&mut T> {
        let (slot_gen, entry) = self.slots.get_mut(index as usize)?;
        if *slot_gen == generation {
            entry.as_mut()
        } else {
            None
        }
    }

    fn remove(&mut self, index: u32, generation: u32) -> Option<T> {
        let slot = self.slots.get_mut(index as usize)?;
        if slot.0 != generation {
            return None;
        }
        let value = slot.1.take()?;
        self.free.push(index);
        Some(value)
    }

    fn drain(&mut self) -> Vec<T> {
        self.free.clear();
        self.slots
            .drain(..)
            .filter_map(|(_, entry)| entry)
            .collect()
    }

    fn values(&self) -> impl Iterator<Item = &T> {
        self.slots.iter().filter_map(|(_, entry)| entry.as_ref())
    }
}

pub struct SwapchainManager {
    device: Arc<VkDevice>,
    resources: Arc<ResourceStore>,
    surface: Option<vk::SurfaceKHR>,
    present_wait: Option<ash::khr::present_wait::Device>,
    acquire_timeline: FenceHandle,
    has_sync: AtomicBool,
    sync_submit_lock: Mutex<()>,
    state: Mutex<SwapchainState>,
    op_lock: Mutex<()>,
}

impl Drop for SwapchainManager {
    fn drop(&mut self) {
        self.device.wait_idle();
        let entries = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.pending_acquires.clear();
            self.has_sync.store(false, Ordering::Release);
            state.table.drain()
        };
        for entry in entries {
            self.cleanup_entry(entry);
        }
        if let Some(surface) = self.surface {
            unsafe {
                self.device
                    .instance
                    .surface_loader
                    .destroy_surface(surface, None);
            }
        }
        self.device.destroy_fence(self.acquire_timeline);
    }
}
#[cfg(test)]
mod tests;

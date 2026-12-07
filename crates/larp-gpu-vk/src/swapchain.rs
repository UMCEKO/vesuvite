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

impl SwapchainManager {
    pub fn new(
        device: Arc<VkDevice>,
        resources: Arc<ResourceStore>,
        surface_desc: WindowSurfaceDesc,
    ) -> BackendResult<Self> {
        let inst = &device.instance;
        let surface = match surface_desc {
            WindowSurfaceDesc::Wayland { display, surface } => {
                let loader = ash::khr::wayland_surface::Instance::new(&inst.entry, &inst.instance);
                let info = vk::WaylandSurfaceCreateInfoKHR::default()
                    .display(display)
                    .surface(surface);
                let s = unsafe { loader.create_wayland_surface(&info, None) }
                    .map_err(|e| vk_err("vkCreateWaylandSurfaceKHR", e))?;
                Some(s)
            }
            WindowSurfaceDesc::Xcb { connection, window } => {
                let loader = ash::khr::xcb_surface::Instance::new(&inst.entry, &inst.instance);
                let info = vk::XcbSurfaceCreateInfoKHR::default()
                    .connection(connection)
                    .window(window);
                let s = unsafe { loader.create_xcb_surface(&info, None) }
                    .map_err(|e| vk_err("vkCreateXcbSurfaceKHR", e))?;
                Some(s)
            }
            WindowSurfaceDesc::SurfaceFactory(factory) => factory(inst.instance.handle().as_raw())
                .filter(|&raw| raw != 0)
                .map(vk::SurfaceKHR::from_raw),
            WindowSurfaceDesc::Headless => None,
        };
        let present_wait = device
            .has_present_wait
            .then(|| ash::khr::present_wait::Device::new(&inst.instance, &device.raw));
        let acquire_timeline = match device.create_fence(0) {
            Ok(f) => f,
            Err(err) => {
                if let Some(s) = surface {
                    unsafe {
                        device.instance.surface_loader.destroy_surface(s, None);
                    }
                }
                return Err(err);
            }
        };
        Ok(Self {
            device,
            resources,
            surface,
            present_wait,
            acquire_timeline,
            has_sync: AtomicBool::new(false),
            sync_submit_lock: Mutex::new(()),
            state: Mutex::new(SwapchainState::new()),
            op_lock: Mutex::new(()),
        })
    }

    pub fn has_active_acquire(&self) -> bool {
        self.has_sync.load(Ordering::Acquire)
    }

    pub fn take_graphics_submit_sync(&self) -> Option<GraphicsAcquireSync<'_>> {
        let guard = self
            .sync_submit_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (pending, bin_waits, timeline_wait, timeline_signal) =
            state.take_graphics_sync(self.acquire_timeline)?;
        self.has_sync
            .store(state.has_active_sync(), Ordering::Release);
        drop(state);
        Some(GraphicsAcquireSync {
            _guard: guard,
            pending,
            bin_waits,
            timeline_wait,
            timeline_signal,
        })
    }

    pub fn restore_graphics_submit_sync(&self, sync: GraphicsAcquireSync<'_>) {
        if !sync.pending.is_empty() {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.restore_graphics_sync(sync.pending);
            self.has_sync
                .store(state.has_active_sync(), Ordering::Release);
        }
    }

    pub fn hdr_display_info(&self) -> Option<[f32; 3]> {
        if std::env::var("LARP_HDR").ok().as_deref() != Some("1") {
            return None;
        }
        let surface = self.surface?;
        let formats = unsafe {
            self.device
                .instance
                .surface_loader
                .get_physical_device_surface_formats(
                    self.device.instance.physical_device,
                    surface,
                )
        }
        .ok()?;
        let has_hdr10 = formats.iter().any(|sf| {
            sf.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT
                && matches!(
                    sf.format,
                    vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32
                )
        });
        if !has_hdr10 {
            return None;
        }
        let max_nits = std::env::var("LARP_HDR_MAX_NITS")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 100.0)
            .unwrap_or(1000.0);
        Some([0.001, max_nits, max_nits])
    }

    pub fn create_swapchain(
        &self,
        width: u32,
        height: u32,
        format: DxgiFormat,
        hdr10: bool,
    ) -> BackendResult<SwapchainHandle> {
        let entry = self.build_swapchain(width, height, format, hdr10, None)?;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (index, generation) = state.table.insert(entry);
        Ok(SwapchainHandle::from_parts(index, generation))
    }

    pub fn resize_swapchain(
        &self,
        swapchain: SwapchainHandle,
        width: u32,
        height: u32,
        format: DxgiFormat,
        hdr10: bool,
    ) -> BackendResult<()> {
        let _op = self.op_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (old_vk, was_fullscreen) = {
            let _sync = self
                .sync_submit_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.clear_swapchain_sync(swapchain);
            self.has_sync
                .store(state.has_active_sync(), Ordering::Release);
            let entry = state
                .table
                .get(swapchain.index(), swapchain.generation())
                .ok_or(BackendError::InvalidHandle("swapchain"))?;
            (entry.vk_swapchain, entry.fullscreen)
        };
        self.device.wait_idle();
        let mut rebuilt = self.build_swapchain(width, height, format, hdr10, old_vk)?;
        rebuilt.fullscreen = was_fullscreen;
        let old_entry = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = state
                .table
                .get_mut(swapchain.index(), swapchain.generation())
            {
                Some(std::mem::replace(entry, rebuilt))
            } else {
                self.cleanup_entry(rebuilt);
                return Err(BackendError::InvalidHandle("swapchain"));
            }
        };
        if let Some(old) = old_entry {
            self.cleanup_entry(old);
        }
        Ok(())
    }

    pub fn destroy_swapchain(&self, swapchain: SwapchainHandle) {
        let _op = self.op_lock.lock().unwrap_or_else(|e| e.into_inner());
        let removed = {
            let _sync = self
                .sync_submit_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.clear_swapchain_sync(swapchain);
            let removed = state
                .table
                .remove(swapchain.index(), swapchain.generation());
            self.has_sync
                .store(state.has_active_sync(), Ordering::Release);
            removed
        };
        if let Some(entry) = removed {
            self.device.wait_idle();
            self.cleanup_entry(entry);
        }
    }

    pub fn acquire_next(&self, swapchain: SwapchainHandle) -> BackendResult<(u32, ImageId)> {
        let _op = self.op_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (vk_sc, slot, acquire_sem, wait_val) = {
            let _sync = self
                .sync_submit_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let (vk_sc, slot, acquire_sem, mut wait_val, slot_pending) = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let entry = state
                    .table
                    .get_mut(swapchain.index(), swapchain.generation())
                    .ok_or(BackendError::InvalidHandle("swapchain"))?;
                let Some(vk_sc) = entry.vk_swapchain else {
                    if entry.images.is_empty() {
                        return Err(BackendError::Other("swapchain has no images".into()));
                    }
                    let slot = entry.frame_slot % entry.images.len();
                    entry.frame_slot = (slot + 1) % entry.images.len();
                    return Ok((slot as u32, entry.images[slot]));
                };
                if entry.acquire_sems.is_empty() {
                    return Err(BackendError::Other(
                        "swapchain has no acquire semaphores".into(),
                    ));
                }
                let slot = entry.frame_slot % entry.acquire_sems.len();
                (
                    vk_sc,
                    slot,
                    entry.acquire_sems[slot],
                    entry.acquire_slot_vals[slot],
                    entry.acquire_slot_pending[slot],
                )
            };
            if slot_pending {
                let flush = {
                    let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    let pos = state
                        .pending_acquires
                        .iter()
                        .position(|p| p.swapchain == swapchain && p.slot == slot);
                    if let Some(idx) = pos {
                        let p = state.pending_acquires.remove(idx);
                        let seq = state.next_seq;
                        state.next_seq = state.next_seq.saturating_add(1);
                        let prev_val = if let Some(entry) =
                            state.table.get_mut(swapchain.index(), swapchain.generation())
                        {
                            let pv = entry.acquire_slot_vals[slot];
                            entry.acquire_slot_vals[slot] = seq;
                            entry.acquire_slot_pending[slot] = false;
                            pv
                        } else {
                            0
                        };
                        self.has_sync
                            .store(state.has_active_sync(), Ordering::Release);
                        Some((p, prev_val, seq))
                    } else {
                        if let Some(entry) = state.table.get(swapchain.index(), swapchain.generation())
                        {
                            wait_val = entry.acquire_slot_vals[slot];
                        }
                        None
                    }
                };
                if let Some((p, prev_val, seq)) = flush {
                    let res = self.device.queue_submit_raw(
                        QueueKind::Graphics,
                        &[],
                        &[],
                        &[(self.acquire_timeline, seq)],
                        &[(p.sem, vk::PipelineStageFlags2::ALL_COMMANDS)],
                        &[],
                    );
                    if let Err(err) = res {
                        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(entry) =
                            state.table.get_mut(swapchain.index(), swapchain.generation())
                        {
                            entry.acquire_slot_vals[slot] = prev_val;
                            entry.acquire_slot_pending[slot] = true;
                            state.pending_acquires.push(p);
                            self.has_sync
                                .store(state.has_active_sync(), Ordering::Release);
                        }
                        return Err(err);
                    }
                    wait_val = seq;
                }
            }
            (vk_sc, slot, acquire_sem, wait_val)
        };
        if wait_val > 0 {
            let _ = self
                .device
                .fence_wait_cpu(self.acquire_timeline, wait_val, u64::MAX)?;
        }
        let (image_index, _suboptimal) = unsafe {
            self.device.ext_swapchain.acquire_next_image(
                vk_sc,
                u64::MAX,
                acquire_sem,
                vk::Fence::null(),
            )
        }
        .map_err(|e| vk_err("vkAcquireNextImageKHR", e))?;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = state
            .table
            .get_mut(swapchain.index(), swapchain.generation())
            .ok_or(BackendError::InvalidHandle("swapchain"))?;
        let image_id = *entry.images.get(image_index as usize).ok_or_else(|| {
            BackendError::Other(format!("swapchain image index {image_index} out of range"))
        })?;
        entry.frame_slot = entry.frame_slot.wrapping_add(1);
        entry.acquire_slot_pending[slot] = true;
        state.pending_acquires.push(PendingAcquire {
            swapchain,
            slot,
            image_index,
            sem: acquire_sem,
        });
        self.has_sync
            .store(state.has_active_sync(), Ordering::Release);
        Ok((image_index, image_id))
    }

    pub fn present(
        &self,
        swapchain: SwapchainHandle,
        image_index: u32,
        _tearing: bool,
        frame_id: u64,
    ) -> BackendResult<PresentStatus> {
        let _op = self.op_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (vk_sc, present_sem, present_fence) = {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let entry = state
                .table
                .get(swapchain.index(), swapchain.generation())
                .ok_or(BackendError::InvalidHandle("swapchain"))?;
            let Some(vk_sc) = entry.vk_swapchain else {
                return Ok(PresentStatus::Ok);
            };
            if entry.present_sems.is_empty() {
                return Err(BackendError::Other(
                    "swapchain has no present semaphores".into(),
                ));
            }
            let idx = image_index as usize % entry.present_sems.len();
            (vk_sc, entry.present_sems[idx], entry.present_fences[idx])
        };
        unsafe {
            self.device
                .raw
                .wait_for_fences(&[present_fence], true, u64::MAX)
                .map_err(|e| vk_err("vkWaitForFences(present)", e))?;
        }
        let _sync = self
            .sync_submit_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (pending_rollback, img_wait_seq, pending_signal_seq) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let res = state.take_present_sync(swapchain, image_index);
            self.has_sync
                .store(state.has_active_sync(), Ordering::Release);
            res
        };
        if let Err(e) = unsafe { self.device.raw.reset_fences(&[present_fence]) } {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.restore_present_sync(swapchain, image_index, pending_rollback, img_wait_seq);
            self.has_sync
                .store(state.has_active_sync(), Ordering::Release);
            return Err(vk_err("vkResetFences(present)", e));
        }
        let mut wait_infos = Vec::with_capacity(pending_rollback.len() + 1);
        for &(p, _) in &pending_rollback {
            wait_infos.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(p.sem)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }
        let tl_sem = self.device.fence_semaphore(self.acquire_timeline);
        if let (Some(seq), Some(sem)) = (img_wait_seq, tl_sem) {
            wait_infos.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(sem)
                    .value(seq)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }
        let mut signal_infos = Vec::with_capacity(2);
        signal_infos.push(
            vk::SemaphoreSubmitInfo::default()
                .semaphore(present_sem)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
        );
        if let (Some(seq), Some(sem)) = (pending_signal_seq, tl_sem) {
            signal_infos.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(sem)
                    .value(seq)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }
        let submit_info = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_infos)
            .signal_semaphore_infos(&signal_infos)];
        let wait_sems = [present_sem];
        let swapchains = [vk_sc];
        let indices = [image_index];
        let present_ids = [frame_id];
        let present_fences = [present_fence];
        let mut present_id_info = vk::PresentIdKHR::default().present_ids(&present_ids);
        let mut present_fence_info =
            vk::SwapchainPresentFenceInfoEXT::default().fences(&present_fences);
        let mut present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_sems)
            .swapchains(&swapchains)
            .image_indices(&indices);
        if self.present_wait.is_some() && frame_id > 0 {
            present_info = present_info.push_next(&mut present_id_info);
        }
        let submit_fence = if self.device.has_swapchain_maint1 {
            present_info = present_info.push_next(&mut present_fence_info);
            vk::Fence::null()
        } else {
            present_fence
        };
        let gfx_slot = self.device.queue(QueueKind::Graphics);
        let queue = gfx_slot.queue.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(e) = unsafe {
            self.device
                .raw
                .queue_submit2(*queue, &submit_info, submit_fence)
        } {
            drop(queue);
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.restore_present_sync(swapchain, image_index, pending_rollback, img_wait_seq);
            self.has_sync
                .store(state.has_active_sync(), Ordering::Release);
            return Err(vk_err("vkQueueSubmit2(present bridge)", e));
        }
        let res = unsafe {
            self.device
                .ext_swapchain
                .queue_present(*queue, &present_info)
        };
        drop(queue);
        match res {
            Ok(false) => Ok(PresentStatus::Ok),
            Ok(true) => Ok(PresentStatus::Suboptimal),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(PresentStatus::OutOfDate),
            Err(e) => Err(vk_err("vkQueuePresentKHR", e)),
        }
    }

    pub fn client_size(&self, swapchain: SwapchainHandle) -> Option<[u32; 2]> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = state.table.get(swapchain.index(), swapchain.generation())?;
        Some([entry.width, entry.height])
    }

    pub fn dpi(&self, swapchain: SwapchainHandle) -> Option<(u32, u32)> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = state.table.get(swapchain.index(), swapchain.generation())?;
        Some((96, entry.height))
    }

    pub fn toggle_fullscreen(&self, swapchain: SwapchainHandle) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = state
            .table
            .get_mut(swapchain.index(), swapchain.generation())
        {
            entry.fullscreen = !entry.fullscreen;
        }
    }

    pub fn raw_swapchain(&self, swapchain: SwapchainHandle) -> Option<vk::SwapchainKHR> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state
            .table
            .get(swapchain.index(), swapchain.generation())
            .and_then(|entry| entry.vk_swapchain)
    }

    fn build_swapchain(
        &self,
        width: u32,
        height: u32,
        format: DxgiFormat,
        hdr10: bool,
        old_swapchain: Option<vk::SwapchainKHR>,
    ) -> BackendResult<SwapchainEntry> {
        let Some(surface) = self.surface else {
            return self.build_headless_swapchain(width, height, format);
        };
        let phys = self.device.instance.physical_device;
        let surface_loader = &self.device.instance.surface_loader;
        let caps =
            unsafe { surface_loader.get_physical_device_surface_capabilities(phys, surface) }
                .map_err(|e| vk_err("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", e))?;
        let formats =
            unsafe { surface_loader.get_physical_device_surface_formats(phys, surface) }
                .unwrap_or_default();
        let present_modes =
            unsafe { surface_loader.get_physical_device_surface_present_modes(phys, surface) }
                .unwrap_or_default();
        let surface_format = pick_surface_format(&formats, format, hdr10);
        let present_mode = pick_present_mode(&present_modes);
        let extent = pick_extent(&caps, width, height);
        let mut image_count = SWAPCHAIN_MIN_IMAGES.max(caps.min_image_count);
        if caps.max_image_count > 0 {
            image_count = image_count.min(caps.max_image_count);
        }
        let desired_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC;
        let image_usage = if (caps.supported_usage_flags & desired_usage) == desired_usage {
            desired_usage
        } else {
            (caps.supported_usage_flags & desired_usage) | vk::ImageUsageFlags::COLOR_ATTACHMENT
        };
        let pre_transform = if caps
            .supported_transforms
            .contains(vk::SurfaceTransformFlagsKHR::IDENTITY)
        {
            vk::SurfaceTransformFlagsKHR::IDENTITY
        } else {
            caps.current_transform
        };
        let composite_alpha = if caps
            .supported_composite_alpha
            .contains(vk::CompositeAlphaFlagsKHR::OPAQUE)
        {
            vk::CompositeAlphaFlagsKHR::OPAQUE
        } else if caps
            .supported_composite_alpha
            .contains(vk::CompositeAlphaFlagsKHR::INHERIT)
        {
            vk::CompositeAlphaFlagsKHR::INHERIT
        } else {
            vk::CompositeAlphaFlagsKHR::from_raw(
                1u32 << caps.supported_composite_alpha.as_raw().trailing_zeros(),
            )
        };
        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(image_count)
            .image_format(surface_format.format)
            .image_color_space(surface_format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(image_usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(pre_transform)
            .composite_alpha(composite_alpha)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_swapchain.unwrap_or(vk::SwapchainKHR::null()));
        let vk_swapchain = unsafe {
            self.device
                .ext_swapchain
                .create_swapchain(&create_info, None)
        }
        .map_err(|e| vk_err("vkCreateSwapchainKHR", e))?;
        let vk_images = unsafe { self.device.ext_swapchain.get_swapchain_images(vk_swapchain) }
            .map_err(|e| {
                unsafe {
                    self.device
                        .ext_swapchain
                        .destroy_swapchain(vk_swapchain, None);
                }
                vk_err("vkGetSwapchainImagesKHR", e)
            })?;
        let actual_format = match surface_format.format {
            vk::Format::B8G8R8A8_UNORM => DxgiFormat::B8G8R8A8_UNORM,
            vk::Format::R8G8B8A8_UNORM => DxgiFormat::R8G8B8A8_UNORM,
            vk::Format::A2B10G10R10_UNORM_PACK32 => DxgiFormat::R10G10B10A2_UNORM,
            vk::Format::R16G16B16A16_SFLOAT => DxgiFormat::R16G16B16A16_FLOAT,
            _ => format,
        };
        let desc = ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: extent.width as u64,
            height: extent.height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: actual_format,
            sample_desc: SampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 0,
            flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        };
        let images: Vec<ImageId> = vk_images
            .into_iter()
            .map(|img| {
                self.resources
                    .register_swapchain_image(img, desc, surface_format.format)
            })
            .collect();
        let sem_count = images.len().max(SWAPCHAIN_MIN_IMAGES as usize);
        let cleanup_partial = |acq_s: &[vk::Semaphore],
                               pres_s: &[vk::Semaphore],
                               pres_f: &[vk::Fence],
                               imgs: &[ImageId]| {
            self.destroy_semaphores(acq_s);
            self.destroy_semaphores(pres_s);
            self.destroy_fences(pres_f);
            for &id in imgs {
                self.resources.unregister_swapchain_image(id);
            }
            unsafe {
                self.device
                    .ext_swapchain
                    .destroy_swapchain(vk_swapchain, None);
            }
        };
        let acquire_sems = match self.create_semaphores(sem_count) {
            Ok(s) => s,
            Err(err) => {
                cleanup_partial(&[], &[], &[], &images);
                return Err(err);
            }
        };
        let present_sems = match self.create_semaphores(sem_count) {
            Ok(s) => s,
            Err(err) => {
                cleanup_partial(&acquire_sems, &[], &[], &images);
                return Err(err);
            }
        };
        let present_fences = match self.create_signaled_fences(sem_count) {
            Ok(f) => f,
            Err(err) => {
                cleanup_partial(&acquire_sems, &present_sems, &[], &images);
                return Err(err);
            }
        };
        let image_len = images.len();
        Ok(SwapchainEntry {
            vk_swapchain: Some(vk_swapchain),
            images,
            acquire_sems,
            acquire_slot_vals: vec![0; sem_count],
            acquire_slot_pending: vec![false; sem_count],
            image_acquire_seq: vec![None; image_len],
            present_sems,
            present_fences,
            frame_slot: 0,
            width: extent.width,
            height: extent.height,
            fullscreen: false,
        })
    }

    fn build_headless_swapchain(
        &self,
        width: u32,
        height: u32,
        format: DxgiFormat,
    ) -> BackendResult<SwapchainEntry> {
        let w = width.max(1);
        let h = height.max(1);
        let resolved_format = if dxgi_to_vk_format(format, false) == vk::Format::UNDEFINED {
            DxgiFormat::R8G8B8A8_UNORM
        } else {
            format
        };
        let desc = ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: w as u64,
            height: h,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: resolved_format,
            sample_desc: SampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 0,
            flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        };
        let mut images = Vec::with_capacity(SWAPCHAIN_MIN_IMAGES as usize);
        for _ in 0..SWAPCHAIN_MIN_IMAGES {
            match self
                .resources
                .create_image(MemoryPool::Textures, &desc, 0, &[], None)
            {
                Ok(id) => images.push(id),
                Err(err) => {
                    for id in images {
                        self.resources.destroy_image(id);
                    }
                    return Err(err);
                }
            }
        }
        Ok(SwapchainEntry {
            vk_swapchain: None,
            images,
            acquire_sems: Vec::new(),
            acquire_slot_vals: Vec::new(),
            acquire_slot_pending: Vec::new(),
            image_acquire_seq: Vec::new(),
            present_sems: Vec::new(),
            present_fences: Vec::new(),
            frame_slot: 0,
            width: w,
            height: h,
            fullscreen: false,
        })
    }

    fn create_semaphores(&self, count: usize) -> BackendResult<Vec<vk::Semaphore>> {
        let info = vk::SemaphoreCreateInfo::default();
        let mut sems = Vec::with_capacity(count);
        for _ in 0..count {
            match unsafe { self.device.raw.create_semaphore(&info, None) } {
                Ok(sem) => sems.push(sem),
                Err(e) => {
                    self.destroy_semaphores(&sems);
                    return Err(vk_err("vkCreateSemaphore", e));
                }
            }
        }
        Ok(sems)
    }

    fn destroy_semaphores(&self, sems: &[vk::Semaphore]) {
        for &sem in sems {
            unsafe {
                self.device.raw.destroy_semaphore(sem, None);
            }
        }
    }

    fn create_signaled_fences(&self, count: usize) -> BackendResult<Vec<vk::Fence>> {
        let info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        let mut fences = Vec::with_capacity(count);
        for _ in 0..count {
            match unsafe { self.device.raw.create_fence(&info, None) } {
                Ok(fence) => fences.push(fence),
                Err(e) => {
                    self.destroy_fences(&fences);
                    return Err(vk_err("vkCreateFence", e));
                }
            }
        }
        Ok(fences)
    }

    fn destroy_fences(&self, fences: &[vk::Fence]) {
        for &fence in fences {
            unsafe {
                self.device.raw.destroy_fence(fence, None);
            }
        }
    }

    fn cleanup_entry(&self, entry: SwapchainEntry) {
        if entry.vk_swapchain.is_some() {
            for id in entry.images {
                self.resources.unregister_swapchain_image(id);
            }
        } else {
            for id in entry.images {
                self.resources.destroy_image(id);
            }
        }
        self.destroy_semaphores(&entry.acquire_sems);
        self.destroy_semaphores(&entry.present_sems);
        self.destroy_fences(&entry.present_fences);
        if let Some(vk_sc) = entry.vk_swapchain {
            unsafe {
                self.device.ext_swapchain.destroy_swapchain(vk_sc, None);
            }
        }
    }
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

fn pick_surface_format(
    formats: &[vk::SurfaceFormatKHR],
    dxgi_format: DxgiFormat,
    hdr10: bool,
) -> vk::SurfaceFormatKHR {
    let desired_fmt = match dxgi_to_vk_format(dxgi_format, false) {
        vk::Format::UNDEFINED => vk::Format::B8G8R8A8_UNORM,
        other => other,
    };
    let desired_cs = if hdr10 {
        vk::ColorSpaceKHR::HDR10_ST2084_EXT
    } else {
        vk::ColorSpaceKHR::SRGB_NONLINEAR
    };
    if let Some(&sf) = formats
        .iter()
        .find(|sf| sf.format == desired_fmt && sf.color_space == desired_cs)
    {
        return sf;
    }
    if hdr10
        && let Some(&sf) = formats.iter().find(|sf| {
            sf.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT
                && matches!(
                    sf.format,
                    vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32
                )
        })
    {
        return sf;
    }
    if let Some(&sf) = formats
        .iter()
        .find(|sf| sf.format == desired_fmt && sf.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
    {
        return sf;
    }
    if let Some(&sf) = formats.iter().find(|sf| {
        sf.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            && matches!(
                sf.format,
                vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
            )
    }) {
        return sf;
    }
    formats.first().copied().unwrap_or(vk::SurfaceFormatKHR {
        format: desired_fmt,
        color_space: desired_cs,
    })
}

fn pick_present_mode(modes: &[vk::PresentModeKHR]) -> vk::PresentModeKHR {
    if std::env::var("LARP_TEARING").ok().as_deref() == Some("1")
        && modes.contains(&vk::PresentModeKHR::IMMEDIATE)
    {
        return vk::PresentModeKHR::IMMEDIATE;
    }
    if modes.contains(&vk::PresentModeKHR::MAILBOX) {
        return vk::PresentModeKHR::MAILBOX;
    }
    vk::PresentModeKHR::FIFO
}

fn pick_extent(caps: &vk::SurfaceCapabilitiesKHR, width: u32, height: u32) -> vk::Extent2D {
    let w = width.max(1);
    let h = height.max(1);
    if caps.current_extent.width != u32::MAX && caps.current_extent.width > 0 {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: w.clamp(
                caps.min_image_extent.width.max(1),
                caps.max_image_extent.width.max(1),
            ),
            height: h.clamp(
                caps.min_image_extent.height.max(1),
                caps.max_image_extent.height.max(1),
            ),
        }
    }
}

fn vk_err(op: &str, err: vk::Result) -> BackendError {
    match err {
        vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
            BackendError::OutOfMemory(format!("{op} failed: {err:?}"))
        }
        vk::Result::ERROR_DEVICE_LOST => BackendError::DeviceLost(format!("{op} failed: {err:?}")),
        _ => BackendError::Driver {
            code: err.as_raw() as i64,
            message: format!("{op} failed: {err:?}"),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_entry(sem_count: usize) -> SwapchainEntry {
        SwapchainEntry {
            vk_swapchain: Some(vk::SwapchainKHR::from_raw(1)),
            images: Vec::new(),
            acquire_sems: (0..sem_count)
                .map(|i| vk::Semaphore::from_raw((i + 10) as u64))
                .collect(),
            acquire_slot_vals: vec![0; sem_count],
            acquire_slot_pending: vec![false; sem_count],
            image_acquire_seq: vec![None; sem_count],
            present_sems: Vec::new(),
            present_fences: Vec::new(),
            frame_slot: 0,
            width: 128,
            height: 128,
            fullscreen: false,
        }
    }

    #[test]
    fn acquire_sync_orders_graphics_submit_present_and_rollback() {
        let mut st = SwapchainState::new();
        let (idx, generation) = st.table.insert(dummy_entry(3));
        let sc = SwapchainHandle::from_parts(idx, generation);
        let tl = FenceHandle::from_parts(7, 1);

        assert!(!st.has_active_sync());
        assert!(st.take_graphics_sync(tl).is_none());

        let sem0 = vk::Semaphore::from_raw(10);
        st.table
            .get_mut(idx, generation)
            .unwrap()
            .acquire_slot_pending[0] = true;
        st.pending_acquires.push(PendingAcquire {
            swapchain: sc,
            slot: 0,
            image_index: 0,
            sem: sem0,
        });
        assert!(st.has_active_sync());

        let (rb0, bin0, tw0, ts0) = st.take_graphics_sync(tl).expect("expected sync");
        assert_eq!(bin0, vec![(sem0, vk::PipelineStageFlags2::ALL_COMMANDS)]);
        assert_eq!(tw0, None);
        assert_eq!(ts0, Some((tl, 1)));
        assert_eq!(st.table.get(idx, generation).unwrap().acquire_slot_vals[0], 1);
        assert!(!st.table.get(idx, generation).unwrap().acquire_slot_pending[0]);
        assert_eq!(
            st.table.get(idx, generation).unwrap().image_acquire_seq[0],
            Some(1)
        );

        st.restore_graphics_sync(rb0);
        assert_eq!(st.table.get(idx, generation).unwrap().acquire_slot_vals[0], 0);
        assert!(st.table.get(idx, generation).unwrap().acquire_slot_pending[0]);
        assert_eq!(
            st.table.get(idx, generation).unwrap().image_acquire_seq[0],
            None
        );
        assert_eq!(st.pending_acquires.len(), 1);

        let (_, bin1, tw1, ts1) = st.take_graphics_sync(tl).expect("expected retry sync");
        assert_eq!(bin1, vec![(sem0, vk::PipelineStageFlags2::ALL_COMMANDS)]);
        assert_eq!(tw1, None);
        assert_eq!(ts1, Some((tl, 2)));
        assert_eq!(st.table.get(idx, generation).unwrap().acquire_slot_vals[0], 2);

        let (_, bin2, tw2, ts2) = st.take_graphics_sync(tl).expect("second submit waits");
        assert!(bin2.is_empty());
        assert_eq!(tw2, Some((tl, 2)));
        assert_eq!(ts2, None);

        let (prb, img_wait, pend_sig) = st.take_present_sync(sc, 0);
        assert!(prb.is_empty());
        assert_eq!(img_wait, Some(2));
        assert_eq!(pend_sig, None);
        assert!(!st.has_active_sync());

        let sem1 = vk::Semaphore::from_raw(11);
        st.table
            .get_mut(idx, generation)
            .unwrap()
            .acquire_slot_pending[1] = true;
        st.pending_acquires.push(PendingAcquire {
            swapchain: sc,
            slot: 1,
            image_index: 1,
            sem: sem1,
        });
        let (prb2, img_wait2, pend_sig2) = st.take_present_sync(sc, 1);
        assert_eq!(prb2.len(), 1);
        assert_eq!(prb2[0].0.sem, sem1);
        assert_eq!(img_wait2, None);
        assert_eq!(pend_sig2, Some(3));
        assert_eq!(st.table.get(idx, generation).unwrap().acquire_slot_vals[1], 3);
        assert!(!st.has_active_sync());
    }
}

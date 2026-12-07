use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use ash::vk;
use larp_gpu_abi::{FenceHandle, QueueKind};

pub const BREADCRUMB_RING_SIZE: usize = 4096;
const MAX_IN_FLIGHT_SUBMITS: usize = 256;

pub struct BreadcrumbTracker {
    next_id: AtomicU32,
    last_submitted_id: AtomicU32,
    last_submit_seq: AtomicU64,
    device_lost: AtomicBool,
    ring: Mutex<Vec<String>>,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    mapped: *mut u32,
}

unsafe impl Send for BreadcrumbTracker {}
unsafe impl Sync for BreadcrumbTracker {}

impl BreadcrumbTracker {
    pub fn new(
        vk_inst: &ash::Instance,
        pdevice: vk::PhysicalDevice,
        raw: &ash::Device,
    ) -> Self {
        let (buf, mem, mapped) = Self::alloc_host_buffer(vk_inst, pdevice, raw)
            .unwrap_or((vk::Buffer::null(), vk::DeviceMemory::null(), ptr::null_mut()));
        Self {
            next_id: AtomicU32::new(1),
            last_submitted_id: AtomicU32::new(0),
            last_submit_seq: AtomicU64::new(0),
            device_lost: AtomicBool::new(false),
            ring: Mutex::new(vec![String::new(); BREADCRUMB_RING_SIZE]),
            buf,
            mem,
            mapped,
        }
    }

    fn alloc_host_buffer(
        vk_inst: &ash::Instance,
        pdevice: vk::PhysicalDevice,
        raw: &ash::Device,
    ) -> Option<(vk::Buffer, vk::DeviceMemory, *mut u32)> {
        let buf_info = vk::BufferCreateInfo::default()
            .size(4)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = unsafe { raw.create_buffer(&buf_info, None) }.ok()?;
        let req = unsafe { raw.get_buffer_memory_requirements(buf) };
        let mem_props = unsafe { vk_inst.get_physical_device_memory_properties(pdevice) };
        let desired =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let type_idx = (0..mem_props.memory_type_count).find(|&i| {
            (req.memory_type_bits & (1u32 << i)) != 0
                && mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(desired)
        });
        let Some(memory_type_index) = type_idx else {
            unsafe { raw.destroy_buffer(buf, None) };
            return None;
        };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size.max(4))
            .memory_type_index(memory_type_index);
        let Ok(mem) = (unsafe { raw.allocate_memory(&alloc_info, None) }) else {
            unsafe { raw.destroy_buffer(buf, None) };
            return None;
        };
        if unsafe { raw.bind_buffer_memory(buf, mem, 0) }.is_err() {
            unsafe {
                raw.free_memory(mem, None);
                raw.destroy_buffer(buf, None);
            }
            return None;
        }
        let Ok(ptr) = (unsafe { raw.map_memory(mem, 0, 4, vk::MemoryMapFlags::empty()) }) else {
            unsafe {
                raw.free_memory(mem, None);
                raw.destroy_buffer(buf, None);
            }
            return None;
        };
        let mapped = ptr.cast::<u32>();
        unsafe { ptr::write_volatile(mapped, 0) };
        Some((buf, mem, mapped))
    }

    pub fn destroy(&self, raw: &ash::Device) {
        if self.mem != vk::DeviceMemory::null() {
            unsafe {
                if !self.mapped.is_null() {
                    raw.unmap_memory(self.mem);
                }
                raw.free_memory(self.mem, None);
            }
        }
        if self.buf != vk::Buffer::null() {
            unsafe { raw.destroy_buffer(self.buf, None) };
        }
    }

    pub fn next_marker(&self, label: &str) -> u32 {
        let id = loop {
            let v = self.next_id.fetch_add(1, Ordering::Relaxed);
            if v != 0 {
                break v;
            }
        };
        {
            let mut ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
            let slot = &mut ring[(id as usize) % BREADCRUMB_RING_SIZE];
            slot.clear();
            slot.push_str(label);
        }
        self.last_submitted_id.store(id, Ordering::Release);
        id
    }

    pub fn record_submit(&self) -> u64 {
        self.last_submit_seq.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub fn last_submit_seq(&self) -> u64 {
        self.last_submit_seq.load(Ordering::Acquire)
    }

    pub fn last_marker_id(&self) -> u32 {
        self.last_submitted_id.load(Ordering::Acquire)
    }

    pub fn label_for(&self, id: u32) -> Option<String> {
        if id == 0 {
            return None;
        }
        let ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let s = &ring[(id as usize) % BREADCRUMB_RING_SIZE];
        if s.is_empty() { None } else { Some(s.clone()) }
    }

    pub fn read_host_marker(&self) -> u32 {
        if self.mapped.is_null() {
            0
        } else {
            unsafe { ptr::read_volatile(self.mapped) }
        }
    }

    pub fn buffer(&self) -> vk::Buffer {
        self.buf
    }

    pub fn mark_device_lost(&self) {
        self.device_lost.store(true, Ordering::Release);
    }

    pub fn is_device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Acquire)
    }
}

struct InFlightSubmit {
    submit_at: Instant,
    queue: QueueKind,
    signals: Vec<(FenceHandle, u64)>,
}

struct GpuBusyState {
    window_start: Instant,
    accumulated_busy_ns: u64,
    active_interval_start: Option<Instant>,
    in_flight: Vec<InFlightSubmit>,
}

pub struct GpuBusyTracker {
    state: Mutex<GpuBusyState>,
    log_timing: bool,
}

impl GpuBusyTracker {
    pub fn new() -> Self {
        let log_timing = std::env::var("LARP_GPU_TIMING")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Self {
            state: Mutex::new(GpuBusyState {
                window_start: Instant::now(),
                accumulated_busy_ns: 0,
                active_interval_start: None,
                in_flight: Vec::new(),
            }),
            log_timing,
        }
    }

    pub fn on_submit(&self, queue: QueueKind, signals: &[(FenceHandle, u64)]) {
        let now = Instant::now();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.active_interval_start.is_none() {
            st.active_interval_start = Some(now);
        }
        st.in_flight.push(InFlightSubmit {
            submit_at: now,
            queue,
            signals: signals.to_vec(),
        });
        if st.in_flight.len() > MAX_IN_FLIGHT_SUBMITS {
            let drain = st.in_flight.len() - MAX_IN_FLIGHT_SUBMITS;
            st.in_flight.drain(0..drain);
        }
    }

    pub fn on_fence_observed(&self, fence: FenceHandle, completed_value: u64) {
        let now = Instant::now();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.in_flight.is_empty() {
            return;
        }
        let mut max_done_by_queue: [Option<Instant>; 3] = [None; 3];
        for entry in &st.in_flight {
            if entry
                .signals
                .iter()
                .any(|&(f, v)| f == fence && v <= completed_value)
            {
                let qi = queue_idx(entry.queue);
                max_done_by_queue[qi] = Some(match max_done_by_queue[qi] {
                    Some(prev) => prev.max(entry.submit_at),
                    None => entry.submit_at,
                });
            }
        }
        let mut i = 0;
        while i < st.in_flight.len() {
            let entry = &st.in_flight[i];
            let done_direct = entry
                .signals
                .iter()
                .any(|&(f, v)| f == fence && v <= completed_value);
            let done_fifo = entry.signals.is_empty()
                && max_done_by_queue[queue_idx(entry.queue)]
                    .is_some_and(|t| entry.submit_at <= t);
            if done_direct || done_fifo {
                let removed = st.in_flight.swap_remove(i);
                if self.log_timing {
                    let ms = now.saturating_duration_since(removed.submit_at).as_secs_f64() * 1000.0;
                    tracing::info!(queue = ?removed.queue, duration_ms = ms, "vk submit completed");
                }
            } else {
                i += 1;
            }
        }
        if st.in_flight.is_empty()
            && let Some(start) = st.active_interval_start.take()
        {
            let clamped = start.max(st.window_start);
            st.accumulated_busy_ns = st
                .accumulated_busy_ns
                .saturating_add(now.saturating_duration_since(clamped).as_nanos() as u64);
        }
    }

    pub fn on_wait_idle(&self) {
        let now = Instant::now();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.log_timing {
            for entry in &st.in_flight {
                let ms = now.saturating_duration_since(entry.submit_at).as_secs_f64() * 1000.0;
                tracing::info!(queue = ?entry.queue, duration_ms = ms, "vk submit idle");
            }
        }
        st.in_flight.clear();
        if let Some(start) = st.active_interval_start.take() {
            let clamped = start.max(st.window_start);
            st.accumulated_busy_ns = st
                .accumulated_busy_ns
                .saturating_add(now.saturating_duration_since(clamped).as_nanos() as u64);
        }
    }

    pub fn pending_fences(&self) -> Vec<FenceHandle> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        for entry in &st.in_flight {
            for &(f, _) in &entry.signals {
                if !out.contains(&f) {
                    out.push(f);
                }
            }
        }
        out
    }

    pub fn take_percent_and_reset(&self) -> Option<f32> {
        let now = Instant::now();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let elapsed_ns = now.saturating_duration_since(st.window_start).as_nanos() as u64;
        let mut busy_ns = st.accumulated_busy_ns;
        if let Some(start) = st.active_interval_start {
            let clamped = start.max(st.window_start);
            busy_ns = busy_ns
                .saturating_add(now.saturating_duration_since(clamped).as_nanos() as u64);
            st.active_interval_start = Some(now);
        }
        st.window_start = now;
        st.accumulated_busy_ns = 0;
        if elapsed_ns == 0 {
            return Some(0.0);
        }
        Some(((busy_ns as f64 / elapsed_ns as f64) * 100.0).clamp(0.0, 100.0) as f32)
    }
}

impl Default for GpuBusyTracker {
    fn default() -> Self {
        Self::new()
    }
}

fn queue_idx(kind: QueueKind) -> usize {
    match kind {
        QueueKind::Graphics => 0,
        QueueKind::Compute => 1,
        QueueKind::Copy => 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn busy_tracker_accumulates_and_resets() {
        let tracker = GpuBusyTracker::new();
        let fence = FenceHandle::from_parts(1, 1);
        let _ = tracker.take_percent_and_reset();
        tracker.on_submit(QueueKind::Graphics, &[(fence, 1)]);
        thread::sleep(Duration::from_millis(10));
        tracker.on_fence_observed(fence, 1);
        let pct = tracker.take_percent_and_reset().expect("busy percent");
        assert!(pct > 0.0 && pct <= 100.0, "unexpected busy pct: {pct}");
        thread::sleep(Duration::from_millis(5));
        let idle = tracker.take_percent_and_reset().expect("idle percent");
        assert_eq!(idle, 0.0);
    }
}

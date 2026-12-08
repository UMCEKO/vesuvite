use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use ash::vk;
use larp_gpu_abi::{FenceHandle, QueueKind};

pub mod bound;
pub mod submit_ring;
pub mod va_map;

pub use bound::*;
pub use submit_ring::*;
pub use va_map::*;

pub const BREADCRUMB_RING_SIZE: usize = 65536;
pub const INDIRECT_TAP_SLOTS: usize = 4096;
pub const INDIRECT_TAP_STRIDE: usize = 16;
pub const INDIRECT_TAP_SENTINEL: u32 = 0xDEAD_BEEF;
const MAX_IN_FLIGHT_SUBMITS: usize = 256;

pub fn breadcrumbs_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("LARP_VK_BREADCRUMBS").as_deref() == Ok("1"))
}

#[derive(Clone, Default)]
struct BreadcrumbEntry {
    id: u32,
    cmd_raw: u64,
    label: String,
}

#[derive(Clone, Copy, Default)]
struct IndirectTapMeta {
    seq: u64,
    marker_id: u32,
    cmd_raw: u64,
    kind: &'static str,
    arg_va: u64,
    arg_offset: u64,
    max_count: u32,
    valid: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndirectTapSnapshot {
    pub marker_id: u32,
    pub cmd_raw: u64,
    pub kind: &'static str,
    pub arg_va: u64,
    pub arg_offset: u64,
    pub max_count: u32,
    pub words: [u32; 3],
}

pub fn tap_exceeds_clamp_limit(kind: &str, words: [u32; 3]) -> bool {
    if words == [INDIRECT_TAP_SENTINEL; 3] {
        return false;
    }
    match kind {
        "dispatch_direct" | "dispatch_indirect" | "clamp_dispatch_pre" => {
            let [x, y, z] = words;
            if x > 65_535 || y > 65_535 || z > 65_535 {
                return true;
            }
            u64::from(x)
                .saturating_mul(u64::from(y))
                .saturating_mul(u64::from(z))
                > 1_048_576
        }
        "clamp_mesh_pre" => words[0] > 65_535 || words[1] > 65_535 || words[2] > 65_535,
        "clamp_draw_pre" | "clamp_draw_indexed_pre" => {
            let [count, instances, _] = words;
            count >= (1 << 23) || u64::from(count).saturating_mul(u64::from(instances)) > (1 << 26)
        }
        _ => false,
    }
}

pub struct BreadcrumbTracker {
    next_id: AtomicU32,
    last_submitted_id: AtomicU32,
    last_submit_seq: AtomicU64,
    device_lost: AtomicBool,
    ring: Mutex<Vec<BreadcrumbEntry>>,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    mapped: *mut u32,
    tap_buf: vk::Buffer,
    tap_mem: vk::DeviceMemory,
    tap_mapped: *mut u32,
    tap_next: AtomicU64,
    tap_meta: Mutex<Vec<IndirectTapMeta>>,
    clamp_hit_count: AtomicU64,
    latch: larp_gpu_abi::HangLatch,
    bound_ring: Mutex<Vec<(u32, BoundSnap)>>,
}

unsafe impl Send for BreadcrumbTracker {}
unsafe impl Sync for BreadcrumbTracker {}

impl BreadcrumbTracker {
    pub fn new(
        vk_inst: &ash::Instance,
        pdevice: vk::PhysicalDevice,
        raw: &ash::Device,
    ) -> Self {
        let (buf, mem, mapped) = Self::alloc_host_buffer(vk_inst, pdevice, raw, 4, 0)
            .unwrap_or((vk::Buffer::null(), vk::DeviceMemory::null(), ptr::null_mut()));
        let (tap_buf, tap_mem, tap_mapped, tap_meta) = if breadcrumbs_enabled() {
            let tap_bytes = (INDIRECT_TAP_SLOTS * INDIRECT_TAP_STRIDE) as u64;
            match Self::alloc_host_buffer(vk_inst, pdevice, raw, tap_bytes, INDIRECT_TAP_SENTINEL) {
                Some((tb, tm, tp)) => (tb, tm, tp, vec![IndirectTapMeta::default(); INDIRECT_TAP_SLOTS]),
                None => (vk::Buffer::null(), vk::DeviceMemory::null(), ptr::null_mut(), Vec::new()),
            }
        } else {
            (vk::Buffer::null(), vk::DeviceMemory::null(), ptr::null_mut(), Vec::new())
        };
        Self {
            next_id: AtomicU32::new(1),
            last_submitted_id: AtomicU32::new(0),
            last_submit_seq: AtomicU64::new(0),
            device_lost: AtomicBool::new(false),
            ring: Mutex::new(vec![BreadcrumbEntry::default(); BREADCRUMB_RING_SIZE]),
            buf,
            mem,
            mapped,
            tap_buf,
            tap_mem,
            tap_mapped,
            tap_next: AtomicU64::new(0),
            tap_meta: Mutex::new(tap_meta),
            clamp_hit_count: AtomicU64::new(0),
            latch: larp_gpu_abi::HangLatch::new(),
            bound_ring: Mutex::new(if breadcrumbs_enabled() {
                vec![(0, BoundSnap::default()); BREADCRUMB_RING_SIZE]
            } else {
                Vec::new()
            }),
        }
    }

    pub fn latch(&self) -> &larp_gpu_abi::HangLatch {
        &self.latch
    }

    pub fn record_bound(&self, id: u32, snap: BoundSnap) {
        let mut ring = self.bound_ring.lock().unwrap_or_else(|e| e.into_inner());
        if ring.is_empty() {
            return;
        }
        let len = ring.len();
        ring[id as usize % len] = (id, snap);
    }

    pub fn bound_for(&self, id: u32) -> Option<BoundSnap> {
        if id == 0 {
            return None;
        }
        let ring = self.bound_ring.lock().unwrap_or_else(|e| e.into_inner());
        if ring.is_empty() {
            return None;
        }
        let (slot_id, snap) = ring[id as usize % ring.len()];
        (slot_id == id).then_some(snap)
    }

    fn alloc_host_buffer(
        vk_inst: &ash::Instance,
        pdevice: vk::PhysicalDevice,
        raw: &ash::Device,
        size: u64,
        init_word: u32,
    ) -> Option<(vk::Buffer, vk::DeviceMemory, *mut u32)> {
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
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
            .allocation_size(req.size.max(size))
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
        let Ok(ptr) = (unsafe { raw.map_memory(mem, 0, size, vk::MemoryMapFlags::empty()) }) else {
            unsafe {
                raw.free_memory(mem, None);
                raw.destroy_buffer(buf, None);
            }
            return None;
        };
        let mapped = ptr.cast::<u32>();
        let words = (size / 4) as usize;
        for i in 0..words {
            unsafe { ptr::write_volatile(mapped.add(i), init_word) };
        }
        Some((buf, mem, mapped))
    }

    pub fn destroy(&self, raw: &ash::Device) {
        if self.tap_mem != vk::DeviceMemory::null() {
            unsafe {
                if !self.tap_mapped.is_null() {
                    raw.unmap_memory(self.tap_mem);
                }
                raw.free_memory(self.tap_mem, None);
            }
        }
        if self.tap_buf != vk::Buffer::null() {
            unsafe { raw.destroy_buffer(self.tap_buf, None) };
        }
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

    pub fn next_marker_for_cmd(&self, cmd_raw: u64, label: &str) -> u32 {
        let id = loop {
            let v = self.next_id.fetch_add(1, Ordering::Relaxed);
            if v != 0 {
                break v;
            }
        };
        {
            let mut ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
            let slot = &mut ring[(id as usize) % BREADCRUMB_RING_SIZE];
            slot.id = id;
            slot.cmd_raw = cmd_raw;
            slot.label.clear();
            slot.label.push_str(label);
        }
        self.last_submitted_id.store(id, Ordering::Release);
        id
    }

    pub fn next_marker(&self, label: &str) -> u32 {
        self.next_marker_for_cmd(0, label)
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
        let entry = &ring[(id as usize) % BREADCRUMB_RING_SIZE];
        if entry.id == 0 {
            return None;
        }
        if entry.id != id {
            return Some(format!("<wrapped/overwritten by {}>", entry.id));
        }
        if entry.label.is_empty() {
            None
        } else {
            Some(entry.label.clone())
        }
    }

    pub fn cmd_for(&self, id: u32) -> Option<u64> {
        if id == 0 {
            return None;
        }
        let ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let entry = &ring[(id as usize) % BREADCRUMB_RING_SIZE];
        (entry.id == id && entry.cmd_raw != 0).then_some(entry.cmd_raw)
    }

    pub fn recent_for_cmd(&self, cmd_raw: u64, up_to_id: u32, limit: usize) -> Vec<(u32, String)> {
        if cmd_raw == 0 || up_to_id == 0 || limit == 0 {
            return Vec::new();
        }
        let ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(limit.min(64));
        let mut cur = up_to_id;
        for _ in 0..BREADCRUMB_RING_SIZE {
            let entry = &ring[(cur as usize) % BREADCRUMB_RING_SIZE];
            if entry.id == cur && entry.cmd_raw == cmd_raw && !entry.label.is_empty() {
                out.push((cur, entry.label.clone()));
                if out.len() >= limit {
                    break;
                }
            }
            if cur <= 1 {
                break;
            }
            cur -= 1;
        }
        out.reverse();
        out
    }

    pub fn pending_for_cmd(
        &self,
        cmd_raw: u64,
        after_id: u32,
        last_id: u32,
        limit: usize,
    ) -> Vec<(u32, String)> {
        if cmd_raw == 0 || limit == 0 || last_id <= after_id {
            return Vec::new();
        }
        let ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let min_live = last_id.saturating_sub((BREADCRUMB_RING_SIZE as u32) - 1);
        let start = after_id.saturating_add(1).max(min_live);
        let mut out = Vec::with_capacity(limit.min(32));
        for cur in start..=last_id {
            let entry = &ring[(cur as usize) % BREADCRUMB_RING_SIZE];
            if entry.id == cur && entry.cmd_raw == cmd_raw && !entry.label.is_empty() {
                out.push((cur, entry.label.clone()));
                if out.len() >= limit {
                    break;
                }
            }
        }
        out
    }

    pub fn record_indirect_tap_tracked(
        &self,
        cmd_raw: u64,
        marker_id: u32,
        kind: &'static str,
        arg_va: u64,
        arg_offset: u64,
        max_count: u32,
    ) -> Option<(vk::Buffer, u64, u64)> {
        if self.tap_buf == vk::Buffer::null() || self.tap_mapped.is_null() {
            return None;
        }
        let mut meta = self.tap_meta.lock().unwrap_or_else(|e| e.into_inner());
        if meta.is_empty() {
            return None;
        }
        let seq = self.tap_next.fetch_add(1, Ordering::Relaxed);
        let slot = (seq as usize) % INDIRECT_TAP_SLOTS;
        unsafe {
            let dst = self.tap_mapped.add(slot * 4);
            for i in 0..4 {
                ptr::write_volatile(dst.add(i), INDIRECT_TAP_SENTINEL);
            }
        }
        meta[slot] = IndirectTapMeta {
            seq,
            marker_id,
            cmd_raw,
            kind,
            arg_va,
            arg_offset,
            max_count,
            valid: true,
        };
        Some((self.tap_buf, (slot * INDIRECT_TAP_STRIDE) as u64, seq))
    }

    pub fn record_indirect_tap(
        &self,
        cmd_raw: u64,
        marker_id: u32,
        kind: &'static str,
        arg_va: u64,
        arg_offset: u64,
        max_count: u32,
    ) -> Option<(vk::Buffer, u64)> {
        self.record_indirect_tap_tracked(cmd_raw, marker_id, kind, arg_va, arg_offset, max_count)
            .map(|(buf, off, _)| (buf, off))
    }

    pub fn collect_indirect_taps(
        &self,
        host_id: u32,
        host_cmd_raw: u64,
    ) -> Vec<IndirectTapSnapshot> {
        if self.tap_mapped.is_null() {
            return Vec::new();
        }
        let meta = self.tap_meta.lock().unwrap_or_else(|e| e.into_inner());
        if meta.is_empty() {
            return Vec::new();
        }
        let lo = host_id.saturating_sub(32);
        let hi = host_id.saturating_add(8);
        let mut selected: Vec<(u64, usize)> = Vec::new();
        let mut cmd_taps: Vec<(u64, usize)> = Vec::new();
        for (idx, entry) in meta.iter().enumerate() {
            if !entry.valid {
                continue;
            }
            if (lo..=hi).contains(&entry.marker_id) {
                selected.push((entry.seq, idx));
            }
            if host_cmd_raw != 0 && entry.cmd_raw == host_cmd_raw {
                cmd_taps.push((entry.seq, idx));
            }
        }
        cmd_taps.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        cmd_taps.truncate(8);
        selected.extend(cmd_taps);
        selected.sort_unstable_by_key(|&(seq, _)| seq);
        selected.dedup_by_key(|pair| pair.0);
        selected
            .into_iter()
            .map(|(_, idx)| {
                let m = meta[idx];
                let words = unsafe {
                    let src = self.tap_mapped.add(idx * 4);
                    [
                        ptr::read_volatile(src),
                        ptr::read_volatile(src.add(1)),
                        ptr::read_volatile(src.add(2)),
                    ]
                };
                IndirectTapSnapshot {
                    marker_id: m.marker_id,
                    cmd_raw: m.cmd_raw,
                    kind: m.kind,
                    arg_va: m.arg_va,
                    arg_offset: m.arg_offset,
                    max_count: m.max_count,
                    words,
                }
            })
            .collect()
    }

    pub fn inspect_completed_taps(&self, taps: &[(usize, u64)]) {
        if taps.is_empty() || self.tap_mapped.is_null() {
            return;
        }
        let mut warns: Vec<(u64, IndirectTapSnapshot)> = Vec::new();
        {
            let meta = self.tap_meta.lock().unwrap_or_else(|e| e.into_inner());
            if meta.is_empty() {
                return;
            }
            for &(slot, expected_seq) in taps {
                let Some(&m) = meta.get(slot) else {
                    continue;
                };
                if !m.valid || m.seq != expected_seq {
                    continue;
                }
                let words = unsafe {
                    let src = self.tap_mapped.add(slot * 4);
                    [
                        ptr::read_volatile(src),
                        ptr::read_volatile(src.add(1)),
                        ptr::read_volatile(src.add(2)),
                    ]
                };
                if tap_exceeds_clamp_limit(m.kind, words) {
                    let hit = self.clamp_hit_count.fetch_add(1, Ordering::Relaxed) + 1;
                    if hit <= 16 || hit.is_power_of_two() {
                        warns.push((
                            hit,
                            IndirectTapSnapshot {
                                marker_id: m.marker_id,
                                cmd_raw: m.cmd_raw,
                                kind: m.kind,
                                arg_va: m.arg_va,
                                arg_offset: m.arg_offset,
                                max_count: m.max_count,
                                words,
                            },
                        ));
                    }
                }
            }
        }
        for (hit, tap) in warns {
            let label = self
                .label_for(tap.marker_id)
                .unwrap_or_else(|| "<none>".to_string());
            let [x, y, z] = tap.words;
            tracing::warn!(
                clamp_hit = hit,
                marker_id = tap.marker_id,
                marker_label = %label,
                cmd_raw = format_args!("{:#x}", tap.cmd_raw),
                kind = tap.kind,
                arg_va = format_args!("{:#x}", tap.arg_va),
                arg_off = format_args!("{:#x}", tap.arg_offset),
                max = tap.max_count,
                raw = format_args!("[{x:#x}, {y:#x}, {z:#x}]"),
                dec = format_args!("[{x}, {y}, {z}]"),
                "vk indirect args exceeded clamp limit"
            );
        }
    }

    pub fn clamp_hit_count(&self) -> u64 {
        self.clamp_hit_count.load(Ordering::Relaxed)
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
    ring: SubmitRing,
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
                ring: SubmitRing::new(),
            }),
            log_timing,
        }
    }

    pub fn ring_snapshot(&self) -> ([SubmitRecord; SUBMIT_RING_LEN], usize) {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.ring.snapshot()
    }

    pub fn record_ring_and_submit(
        &self,
        rec: Option<SubmitRecord>,
        in_flight: Option<(QueueKind, &[(FenceHandle, u64)])>,
    ) {
        if rec.is_none() && in_flight.is_none() {
            return;
        }
        let now = Instant::now();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = rec {
            st.ring.push(rec);
        }
        let Some((queue, signals)) = in_flight else {
            return;
        };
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
    use ash::vk::Handle as _;
    use std::thread;
    use std::time::Duration;

    fn test_tracker() -> BreadcrumbTracker {
        BreadcrumbTracker {
            next_id: AtomicU32::new(1),
            last_submitted_id: AtomicU32::new(0),
            last_submit_seq: AtomicU64::new(0),
            device_lost: AtomicBool::new(false),
            ring: Mutex::new(vec![BreadcrumbEntry::default(); BREADCRUMB_RING_SIZE]),
            buf: vk::Buffer::null(),
            mem: vk::DeviceMemory::null(),
            mapped: ptr::null_mut(),
            tap_buf: vk::Buffer::null(),
            tap_mem: vk::DeviceMemory::null(),
            tap_mapped: ptr::null_mut(),
            tap_next: AtomicU64::new(0),
            tap_meta: Mutex::new(Vec::new()),
            clamp_hit_count: AtomicU64::new(0),
            latch: larp_gpu_abi::HangLatch::new(),
            bound_ring: Mutex::new(Vec::new()),
        }
    }

    fn test_tracker_with_bound_ring() -> BreadcrumbTracker {
        BreadcrumbTracker {
            bound_ring: Mutex::new(vec![(0, BoundSnap::default()); 8]),
            ..test_tracker()
        }
    }

    #[test]
    fn bound_ring_is_noop_when_empty() {
        let tracker = test_tracker();
        tracker.record_bound(1, BoundSnap::default());
        assert_eq!(tracker.bound_for(1), None);
    }

    #[test]
    fn bound_ring_exact_id_match_and_wrap_guard() {
        let tracker = test_tracker_with_bound_ring();
        let snap = BoundSnap {
            op: OpKind::Dispatch,
            gfx_pso: 7,
            ..Default::default()
        };
        tracker.record_bound(3, snap);
        assert_eq!(tracker.bound_for(3), Some(snap));
        assert_eq!(tracker.bound_for(11), None);
        assert_eq!(tracker.bound_for(0), None);
        tracker.record_bound(11, BoundSnap::default());
        assert_eq!(tracker.bound_for(3), None);
        assert!(tracker.bound_for(11).is_some());
    }

    fn test_tracker_with_tap(backing: &mut [u32]) -> BreadcrumbTracker {
        assert_eq!(backing.len(), INDIRECT_TAP_SLOTS * 4);
        BreadcrumbTracker {
            tap_buf: vk::Buffer::from_raw(1),
            tap_mapped: backing.as_mut_ptr(),
            tap_meta: Mutex::new(vec![IndirectTapMeta::default(); INDIRECT_TAP_SLOTS]),
            ..test_tracker()
        }
    }

    #[test]
    fn breadcrumb_exact_match_and_wraparound_aliasing_guard() {
        let tracker = test_tracker();
        assert_eq!(tracker.label_for(0), None);
        assert_eq!(tracker.label_for(42), None);
        assert_eq!(tracker.cmd_for(42), None);

        let id1 = tracker.next_marker_for_cmd(0x1111, "first_pass");
        let id2 = tracker.next_marker("global_pass");
        assert_eq!(id1, 1);
        assert_eq!(id2, 2);
        assert_eq!(tracker.label_for(id1).as_deref(), Some("first_pass"));
        assert_eq!(tracker.cmd_for(id1), Some(0x1111));
        assert_eq!(tracker.label_for(id2).as_deref(), Some("global_pass"));
        assert_eq!(tracker.cmd_for(id2), None);

        let mut last = id2;
        for i in 0..BREADCRUMB_RING_SIZE {
            last = tracker.next_marker_for_cmd(0x2222, &format!("wrap_{i}"));
        }
        let expected_overwriter = id1 + (BREADCRUMB_RING_SIZE as u32);
        assert_eq!(
            tracker.label_for(id1),
            Some(format!("<wrapped/overwritten by {expected_overwriter}>"))
        );
        assert_eq!(tracker.cmd_for(id1), None);
        assert_eq!(
            tracker.label_for(last).as_deref(),
            Some(format!("wrap_{}", BREADCRUMB_RING_SIZE - 1).as_str())
        );
        assert_eq!(tracker.cmd_for(last), Some(0x2222));
    }

    #[test]
    fn breadcrumb_recent_and_pending_filter_by_cmd_raw() {
        let tracker = test_tracker();
        let a1 = tracker.next_marker_for_cmd(0xAAA, "a1");
        let _b1 = tracker.next_marker_for_cmd(0xBBB, "b1");
        let a2 = tracker.next_marker_for_cmd(0xAAA, "a2");
        let _g1 = tracker.next_marker("g1");
        let a3 = tracker.next_marker_for_cmd(0xAAA, "a3");
        let _b2 = tracker.next_marker_for_cmd(0xBBB, "b2");
        let a4 = tracker.next_marker_for_cmd(0xAAA, "a4");
        let a5 = tracker.next_marker_for_cmd(0xAAA, "a5");
        let last = tracker.next_marker_for_cmd(0xBBB, "b3");

        assert_eq!(
            tracker.recent_for_cmd(0xAAA, a3, 10),
            vec![
                (a1, "a1".to_string()),
                (a2, "a2".to_string()),
                (a3, "a3".to_string()),
            ]
        );
        assert_eq!(
            tracker.recent_for_cmd(0xAAA, a3, 2),
            vec![(a2, "a2".to_string()), (a3, "a3".to_string())]
        );
        assert_eq!(
            tracker.pending_for_cmd(0xAAA, a3, last, 10),
            vec![(a4, "a4".to_string()), (a5, "a5".to_string())]
        );
        assert_eq!(
            tracker.pending_for_cmd(0xAAA, a3, last, 1),
            vec![(a4, "a4".to_string())]
        );
        assert!(tracker.pending_for_cmd(0xAAA, last, last, 8).is_empty());
        assert!(tracker.recent_for_cmd(0, a3, 8).is_empty());
        assert!(tracker.pending_for_cmd(0, a3, last, 8).is_empty());
    }

    #[test]
    fn indirect_tap_sentinel_collection_and_clamp_hit_detection() {
        let mut backing = vec![0u32; INDIRECT_TAP_SLOTS * 4];
        let tracker = test_tracker_with_tap(&mut backing);

        let m1 = tracker.next_marker_for_cmd(0x100, "pass_ok");
        let (buf1, off1, seq1) = tracker
            .record_indirect_tap_tracked(0x100, m1, "dispatch_direct", 0x1000, 0x20, 1)
            .expect("tap1");
        assert_eq!(buf1.as_raw(), 1);
        assert_eq!(off1, 0);
        assert_eq!(
            &backing[0..4],
            &[INDIRECT_TAP_SENTINEL; 4],
            "unexecuted tap must be initialized to sentinel"
        );

        let m2 = tracker.next_marker_for_cmd(0x100, "pass_bad");
        let (_, off2, seq2) = tracker
            .record_indirect_tap_tracked(0x100, m2, "dispatch_indirect", 0x2000, 0x40, 1)
            .expect("tap2");
        assert_eq!(off2, INDIRECT_TAP_STRIDE as u64);

        let m3 = tracker.next_marker_for_cmd(0x200, "other_cmd");
        let (_, off3, seq3) = tracker
            .record_indirect_tap_tracked(0x200, m3, "clamp_draw_pre", 0x3000, 0x0, 4)
            .expect("tap3");
        assert_eq!(off3, (2 * INDIRECT_TAP_STRIDE) as u64);

        // Simulate GPU copies completing for tap1 (ok), tap2 (corrupt dispatch), tap3 (corrupt draw).
        backing[0..3].copy_from_slice(&[64, 1, 1]);
        backing[4..7].copy_from_slice(&[70_000, 1, 1]);
        backing[8..11].copy_from_slice(&[1 << 23, 1, 0]);

        let snaps = tracker.collect_indirect_taps(m2, 0x100);
        assert_eq!(snaps.len(), 3);
        assert_eq!(snaps[0].words, [64, 1, 1]);
        assert_eq!(snaps[1].words, [70_000, 1, 1]);
        assert_eq!(snaps[2].words, [1 << 23, 1, 0]);

        assert!(!tap_exceeds_clamp_limit(
            "dispatch_direct",
            [INDIRECT_TAP_SENTINEL; 3]
        ));
        assert!(!tap_exceeds_clamp_limit("dispatch_direct", [1024, 1024, 1]));
        assert!(tap_exceeds_clamp_limit("dispatch_direct", [1024, 1025, 1]));
        assert!(tap_exceeds_clamp_limit("clamp_mesh_pre", [65_536, 1, 1]));
        assert!(!tap_exceeds_clamp_limit("clamp_mesh_post", [65_536, 1, 1]));
        assert!(tap_exceeds_clamp_limit("clamp_draw_pre", [1 << 23, 1, 0]));

        tracker.inspect_completed_taps(&[(0, seq1), (1, seq2), (2, seq3), (1, seq2 + 99)]);
        assert_eq!(tracker.clamp_hit_count(), 2);
    }

    #[test]
    fn busy_tracker_accumulates_and_resets() {
        let tracker = GpuBusyTracker::new();
        let fence = FenceHandle::from_parts(1, 1);
        let _ = tracker.take_percent_and_reset();
        let signals = [(fence, 1)];
        tracker.record_ring_and_submit(None, Some((QueueKind::Graphics, &signals[..])));
        thread::sleep(Duration::from_millis(10));
        tracker.on_fence_observed(fence, 1);
        let pct = tracker.take_percent_and_reset().expect("busy percent");
        assert!(pct > 0.0 && pct <= 100.0, "unexpected busy pct: {pct}");
        thread::sleep(Duration::from_millis(5));
        let idle = tracker.take_percent_and_reset().expect("idle percent");
        assert_eq!(idle, 0.0);
    }

    #[test]
    fn record_ring_and_submit_splits_ring_and_in_flight() {
        let tracker = GpuBusyTracker::new();
        let fence = FenceHandle::from_parts(2, 1);
        let rec = SubmitRecord {
            submit_seq: 7,
            ..Default::default()
        };
        tracker.record_ring_and_submit(Some(rec), None);
        assert_eq!(tracker.ring_snapshot().1, 1);
        assert!(tracker.pending_fences().is_empty());
        let signals = [(fence, 3)];
        tracker.record_ring_and_submit(Some(rec), Some((QueueKind::Compute, &signals[..])));
        let (snap, n) = tracker.ring_snapshot();
        assert_eq!(n, 2);
        assert_eq!([snap[0].seq, snap[1].seq], [1, 2]);
        assert_eq!(tracker.pending_fences(), vec![fence]);
        tracker.record_ring_and_submit(None, None);
        assert_eq!(tracker.ring_snapshot().1, 2);
    }
}

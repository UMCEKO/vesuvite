use std::sync::{Arc, Mutex};

use ash::vk;
use larp_gpu_abi::{
    BackendError, BackendResult, FenceHandle, QueryKind, QueryPoolHandle, QueueKind,
};

use super::device::VkDevice;

#[derive(Clone, Copy, PartialEq, Eq)]
enum QuerySlotState {
    Ready,
    UsedInFlight,
    Resolved(FenceHandle, u64),
}

#[derive(Clone, Copy)]
struct QuerySlot {
    state: QuerySlotState,
    last_use_seq: u64,
    unsubmitted_uses: u32,
    pending_fences: [Option<(FenceHandle, u64)>; 3],
    untracked_pending: bool,
}

impl QuerySlot {
    fn record_submit_fence(&mut self, device: &VkDevice, submitted: Option<(FenceHandle, u64)>) {
        let Some((fence, value)) = submitted else {
            self.untracked_pending = true;
            return;
        };
        for entry in &mut self.pending_fences {
            if let Some((f, v)) = entry
                && *f == fence
            {
                *v = (*v).max(value);
                return;
            }
        }
        for entry in &mut self.pending_fences {
            let reusable = match *entry {
                None => true,
                Some((f, v)) => device.fence_value_raw(f).is_some_and(|cur| cur >= v),
            };
            if reusable {
                *entry = Some((fence, value));
                return;
            }
        }
        self.untracked_pending = true;
    }

    fn can_host_reset(&self, device: &VkDevice) -> bool {
        if self.unsubmitted_uses != 0
            || self.untracked_pending
            || !matches!(self.state, QuerySlotState::Resolved(_, _))
        {
            return false;
        }
        self.pending_fences
            .iter()
            .flatten()
            .all(|&(f, v)| device.fence_value_raw(f).is_some_and(|cur| cur >= v))
    }
}

struct QueryPoolEntry {
    pool: vk::QueryPool,
    kind: QueryKind,
    use_seq: u64,
    slots: Vec<QuerySlot>,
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
}

pub struct TimingManager {
    device: Arc<VkDevice>,
    pools: Mutex<SlotTable<QueryPoolEntry>>,
}

impl TimingManager {
    pub fn new(device: Arc<VkDevice>) -> Self {
        Self {
            device,
            pools: Mutex::new(SlotTable::new()),
        }
    }

    pub fn create_query_pool(&self, kind: QueryKind, count: u32) -> BackendResult<QueryPoolHandle> {
        if count == 0 {
            return Err(BackendError::InvalidArgument(
                "query pool count must be non-zero".into(),
            ));
        }
        let query_type = match kind {
            QueryKind::Timestamp => vk::QueryType::TIMESTAMP,
            QueryKind::Occlusion | QueryKind::BinaryOcclusion => vk::QueryType::OCCLUSION,
        };
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(query_type)
            .query_count(count);
        let pool = unsafe { self.device.raw.create_query_pool(&info, None) }.map_err(|e| {
            BackendError::Driver {
                code: e.as_raw() as i64,
                message: format!("vkCreateQueryPool failed: {e:?}"),
            }
        })?;
        let host_reset = self.device.host_query_reset();
        if host_reset {
            unsafe {
                self.device.raw.reset_query_pool(pool, 0, count);
            }
        }
        let initial_state = if host_reset {
            QuerySlotState::Ready
        } else {
            QuerySlotState::UsedInFlight
        };
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        let (index, generation) = table.insert(QueryPoolEntry {
            pool,
            kind,
            use_seq: 0,
            slots: vec![
                QuerySlot {
                    state: initial_state,
                    last_use_seq: 0,
                    unsubmitted_uses: 0,
                    pending_fences: [None; 3],
                    untracked_pending: false,
                };
                count as usize
            ],
        });
        Ok(QueryPoolHandle::from_parts(index, generation))
    }

    pub fn destroy_query_pool(&self, pool: QueryPoolHandle) {
        let removed = {
            let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
            table.remove(pool.index(), pool.generation())
        };
        if let Some(entry) = removed {
            unsafe {
                self.device.raw.destroy_query_pool(entry.pool, None);
            }
        }
    }

    pub fn get_pool(&self, pool: QueryPoolHandle) -> Option<(vk::QueryPool, QueryKind)> {
        let table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        table
            .get(pool.index(), pool.generation())
            .map(|entry| (entry.pool, entry.kind))
    }

    pub fn mark_and_needs_reset(
        &self,
        pool: QueryPoolHandle,
        index: u32,
    ) -> Option<(vk::QueryPool, QueryKind, bool)> {
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        let entry = table.get_mut(pool.index(), pool.generation())?;
        let idx = index as usize;
        let Some(current) = entry.slots.get(idx).copied() else {
            return Some((entry.pool, entry.kind, false));
        };
        let needs_reset = match current.state {
            QuerySlotState::Ready => false,
            QuerySlotState::Resolved(_, _)
                if self.device.host_query_reset()
                    && !self.device.diag.is_device_lost()
                    && current.can_host_reset(&self.device) =>
            {
                let mut run_start = idx;
                while run_start > 0 && entry.slots[run_start - 1].can_host_reset(&self.device) {
                    run_start -= 1;
                }
                let mut run_end = idx + 1;
                while run_end < entry.slots.len()
                    && entry.slots[run_end].can_host_reset(&self.device)
                {
                    run_end += 1;
                }
                unsafe {
                    self.device.raw.reset_query_pool(
                        entry.pool,
                        run_start as u32,
                        (run_end - run_start) as u32,
                    );
                }
                for s in &mut entry.slots[run_start..run_end] {
                    s.state = QuerySlotState::Ready;
                    s.pending_fences = [None; 3];
                    s.untracked_pending = false;
                }
                false
            }
            _ => true,
        };
        entry.use_seq = entry.use_seq.wrapping_add(1);
        entry.slots[idx].last_use_seq = entry.use_seq;
        entry.slots[idx].unsubmitted_uses = entry.slots[idx].unsubmitted_uses.saturating_add(1);
        entry.slots[idx].state = QuerySlotState::UsedInFlight;
        Some((entry.pool, entry.kind, needs_reset))
    }

    pub fn mark_queries_submitted(
        &self,
        written: &[(QueryPoolHandle, u32)],
        resolved: &[(QueryPoolHandle, u32, u32, u64)],
        submitted: Option<(FenceHandle, u64)>,
    ) {
        if written.is_empty() && resolved.is_empty() {
            return;
        }
        let host_reset = self.device.host_query_reset();
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        for &(pool, index) in written {
            let Some(entry) = table.get_mut(pool.index(), pool.generation()) else {
                continue;
            };
            let matched_by_resolve = resolved.iter().any(|&(rp, start, count, seq)| {
                rp == pool
                    && index >= start
                    && index < start.saturating_add(count)
                    && entry
                        .slots
                        .get(index as usize)
                        .is_some_and(|s| s.last_use_seq == seq)
            });
            if !matched_by_resolve {
                entry.use_seq = entry.use_seq.wrapping_add(1);
            }
            let bumped = entry.use_seq;
            if let Some(s) = entry.slots.get_mut(index as usize) {
                s.unsubmitted_uses = s.unsubmitted_uses.saturating_sub(1);
                s.record_submit_fence(&self.device, submitted);
                s.state = QuerySlotState::UsedInFlight;
                if !matched_by_resolve {
                    s.last_use_seq = bumped;
                }
            }
        }
        for &(pool, start, count, seq) in resolved {
            let Some(entry) = table.get_mut(pool.index(), pool.generation()) else {
                continue;
            };
            let lo = (start as usize).min(entry.slots.len());
            let hi = lo.saturating_add(count as usize).min(entry.slots.len());
            let mut need_bump = false;
            for s in &mut entry.slots[lo..hi] {
                s.unsubmitted_uses = s.unsubmitted_uses.saturating_sub(1);
                s.record_submit_fence(&self.device, submitted);
                if let Some((fence, value)) = submitted
                    && host_reset
                    && !s.untracked_pending
                    && s.last_use_seq == seq
                    && s.unsubmitted_uses == 0
                {
                    s.state = QuerySlotState::Resolved(fence, value);
                } else {
                    s.state = QuerySlotState::UsedInFlight;
                    need_bump = true;
                }
            }
            if need_bump {
                entry.use_seq = entry.use_seq.wrapping_add(1);
                let bumped = entry.use_seq;
                for s in &mut entry.slots[lo..hi] {
                    if !matches!(s.state, QuerySlotState::Resolved(_, _)) {
                        s.last_use_seq = bumped;
                    }
                }
            }
        }
    }

    pub fn cancel_written(&self, written: &[(QueryPoolHandle, u32)]) {
        if written.is_empty() {
            return;
        }
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        for &(pool, index) in written {
            let Some(entry) = table.get_mut(pool.index(), pool.generation()) else {
                continue;
            };
            if let Some(s) = entry.slots.get_mut(index as usize) {
                s.unsubmitted_uses = s.unsubmitted_uses.saturating_sub(1);
            }
        }
    }

    pub fn record_resolve(
        &self,
        pool: QueryPoolHandle,
        start: u32,
        count: u32,
    ) -> Option<(vk::QueryPool, u64)> {
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        let entry = table.get_mut(pool.index(), pool.generation())?;
        entry.use_seq = entry.use_seq.wrapping_add(1);
        let seq = entry.use_seq;
        let lo = (start as usize).min(entry.slots.len());
        let hi = lo.saturating_add(count as usize).min(entry.slots.len());
        for s in &mut entry.slots[lo..hi] {
            s.last_use_seq = seq;
            s.unsubmitted_uses = s.unsubmitted_uses.saturating_add(1);
            s.state = QuerySlotState::UsedInFlight;
        }
        Some((entry.pool, seq))
    }

    pub fn cancel_resolved(&self, resolved: &[(QueryPoolHandle, u32, u32, u64)]) {
        if resolved.is_empty() {
            return;
        }
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        for &(pool, start, count, _) in resolved {
            let Some(entry) = table.get_mut(pool.index(), pool.generation()) else {
                continue;
            };
            let lo = (start as usize).min(entry.slots.len());
            let hi = lo.saturating_add(count as usize).min(entry.slots.len());
            for s in &mut entry.slots[lo..hi] {
                s.unsubmitted_uses = s.unsubmitted_uses.saturating_sub(1);
            }
        }
    }

    pub fn queue_clock(&self, queue: QueueKind) -> Option<(u64, u64)> {
        if queue == QueueKind::Copy {
            return None;
        }
        let period_ns = self.device.caps.timestamp_period_ns;
        if period_ns <= 0.0 || !period_ns.is_finite() {
            return None;
        }
        let hz = (1e9_f64 / period_ns as f64).round().max(1.0) as u64;
        if let Some(ext) = self.device.ext_calibrated_ts.as_ref() {
            let raw_infos = [
                vk::CalibratedTimestampInfoEXT::default().time_domain(vk::TimeDomainEXT::DEVICE),
                vk::CalibratedTimestampInfoEXT::default()
                    .time_domain(vk::TimeDomainEXT::CLOCK_MONOTONIC_RAW),
            ];
            if let Ok((timestamps, _)) = unsafe { ext.get_calibrated_timestamps(&raw_infos) }
                && let Some(&gpu_now) = timestamps.first()
            {
                return Some((gpu_now, hz));
            }
            let mono_infos = [
                vk::CalibratedTimestampInfoEXT::default().time_domain(vk::TimeDomainEXT::DEVICE),
                vk::CalibratedTimestampInfoEXT::default()
                    .time_domain(vk::TimeDomainEXT::CLOCK_MONOTONIC),
            ];
            if let Ok((timestamps, _)) = unsafe { ext.get_calibrated_timestamps(&mono_infos) }
                && let Some(&gpu_now) = timestamps.first()
            {
                return Some((gpu_now, hz));
            }
        }
        if let Some(khr) = self.device.ext_calibrated_ts_khr.as_ref() {
            let raw_infos = [
                vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE),
                vk::CalibratedTimestampInfoKHR::default()
                    .time_domain(vk::TimeDomainKHR::CLOCK_MONOTONIC_RAW),
            ];
            if let Ok((timestamps, _)) = unsafe { khr.get_calibrated_timestamps(&raw_infos) }
                && let Some(&gpu_now) = timestamps.first()
            {
                return Some((gpu_now, hz));
            }
            let mono_infos = [
                vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE),
                vk::CalibratedTimestampInfoKHR::default()
                    .time_domain(vk::TimeDomainKHR::CLOCK_MONOTONIC),
            ];
            if let Ok((timestamps, _)) = unsafe { khr.get_calibrated_timestamps(&mono_infos) }
                && let Some(&gpu_now) = timestamps.first()
            {
                return Some((gpu_now, hz));
            }
        }
        None
    }
}

impl Drop for TimingManager {
    fn drop(&mut self) {
        let entries = {
            let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
            table.drain()
        };
        for entry in entries {
            unsafe {
                self.device.raw.destroy_query_pool(entry.pool, None);
            }
        }
    }
}

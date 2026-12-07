use std::sync::{Arc, Mutex};

use ash::vk;
use larp_gpu_abi::{BackendError, BackendResult, QueryKind, QueryPoolHandle, QueueKind};

use super::device::VkDevice;

struct QueryPoolEntry {
    pool: vk::QueryPool,
    kind: QueryKind,
    used: Vec<bool>,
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
        if self.device.has_host_query_reset {
            unsafe {
                self.device.raw.reset_query_pool(pool, 0, count);
            }
        }
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        let (index, generation) = table.insert(QueryPoolEntry {
            pool,
            kind,
            used: vec![!self.device.has_host_query_reset; count as usize],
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
        let slot = table.slots.get_mut(pool.index() as usize)?;
        if slot.0 != pool.generation() {
            return None;
        }
        let entry = slot.1.as_mut()?;
        let needs_reset = if let Some(used) = entry.used.get_mut(index as usize) {
            let prev = *used;
            *used = true;
            prev
        } else {
            false
        };
        Some((entry.pool, entry.kind, needs_reset))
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

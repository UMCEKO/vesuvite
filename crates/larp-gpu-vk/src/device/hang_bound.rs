use std::sync::TryLockError;

use super::*;

impl VkDevice {
    pub(super) fn dump_bound_section(&self, host_id: u32) {
        self.log_bound_marker("host_marker", None, host_id);
        if host_id != 0 && host_id != u32::MAX {
            self.log_bound_marker("stuck_next_host_marker", None, host_id + 1);
        }
        let Some(cp) = self.ext_diag_checkpoints.as_ref() else {
            return;
        };
        self.dump_checkpoint_bound(cp, "graphics", &self.graphics_queue);
        let compute_distinct = self.compute_queue.family != self.graphics_queue.family
            || self.compute_queue.index != self.graphics_queue.index;
        if compute_distinct {
            self.dump_checkpoint_bound(cp, "compute", &self.compute_queue);
        }
        let copy_distinct = (self.copy_queue.family != self.graphics_queue.family
            || self.copy_queue.index != self.graphics_queue.index)
            && (self.copy_queue.family != self.compute_queue.family
                || self.copy_queue.index != self.compute_queue.index);
        if copy_distinct {
            self.dump_checkpoint_bound(cp, "copy", &self.copy_queue);
        }
    }

    fn log_bound_marker(&self, role: &'static str, queue: Option<&str>, marker_id: u32) {
        let Some(snap) = self.diag.bound_for(marker_id) else {
            return;
        };
        let label = self
            .diag
            .label_for(marker_id)
            .unwrap_or_else(|| "<unknown>".to_string());
        let arg_va_verdict = (snap.arg_va != 0).then(|| self.describe_va(snap.arg_va).to_string());
        tracing::error!(
            role,
            queue,
            marker_id,
            label = %label,
            bound = %snap,
            arg_va_verdict = arg_va_verdict.as_deref(),
            "vk diag bound state"
        );
    }

    fn dump_checkpoint_bound(
        &self,
        cp: &ash::nv::device_diagnostic_checkpoints::Device,
        queue_name: &'static str,
        slot: &QueueSlot,
    ) {
        let guard = match slot.queue.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => {
                tracing::warn!(
                    queue = queue_name,
                    "vk diag bound checkpoints skipped: queue lock busy"
                );
                return;
            }
        };
        let len = unsafe { cp.get_queue_checkpoint_data_len(*guard) };
        if len == 0 {
            return;
        }
        let mut data = vec![vk::CheckpointDataNV::default(); len];
        let mut count = len as u32;
        unsafe {
            (cp.fp().get_queue_checkpoint_data_nv)(*guard, &mut count, data.as_mut_ptr());
        }
        drop(guard);
        data.truncate(count as usize);
        for entry in &data {
            if !entry.stage.contains(vk::PipelineStageFlags::BOTTOM_OF_PIPE) {
                continue;
            }
            let id = entry.p_checkpoint_marker as usize as u32;
            self.log_bound_marker("checkpoint_bottom", Some(queue_name), id);
            if id != 0 && id != u32::MAX {
                self.log_bound_marker("checkpoint_bottom_next", Some(queue_name), id + 1);
            }
        }
    }
}

use std::sync::TryLockError;

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DumpPlan {
    full: bool,
    fault: bool,
    notice: Option<u64>,
}

fn gate_action(
    gate: larp_gpu_abi::HangGate,
    reason: larp_gpu_abi::HangReason,
    lost: bool,
) -> DumpPlan {
    match gate {
        larp_gpu_abi::HangGate::Dump => DumpPlan {
            full: true,
            fault: lost || matches!(reason, larp_gpu_abi::HangReason::DeviceLost),
            notice: None,
        },
        larp_gpu_abi::HangGate::Notice { suppressed } => DumpPlan {
            full: false,
            fault: false,
            notice: Some(suppressed),
        },
        larp_gpu_abi::HangGate::Silent => DumpPlan {
            full: false,
            fault: false,
            notice: None,
        },
    }
}

impl VkDevice {
    pub fn dump_gpu_hang_diagnostics(&self) {
        self.dump_gpu_hang_diagnostics_for(larp_gpu_abi::HangReason::Manual);
    }

    pub fn dump_gpu_hang_diagnostics_for(&self, reason: larp_gpu_abi::HangReason) {
        if matches!(reason, larp_gpu_abi::HangReason::DeviceLost) {
            self.diag.mark_device_lost();
        }
        let gate = self.diag.latch().gate(reason);
        let lost = self.diag.is_device_lost();
        let plan = gate_action(gate, reason, lost);
        if let Some(suppressed) = plan.notice {
            tracing::error!(
                ?reason,
                suppressed,
                "vk gpu hang diagnostics already dumped; suppressing repeats"
            );
            return;
        }
        if !plan.full {
            return;
        }
        self.dump_gpu_hang_body(plan.fault);
    }

    fn dump_gpu_hang_body(&self, fault: bool) {
        let submit_seq = self.diag.last_submit_seq();
        let last_id = self.diag.last_marker_id();
        let last_label = self
            .diag
            .label_for(last_id)
            .unwrap_or_else(|| "<none>".to_string());
        let host_id = self.diag.read_host_marker();
        let host_cmd_raw = self.diag.cmd_for(host_id).unwrap_or(0);
        let host_label = self
            .diag
            .label_for(host_id)
            .unwrap_or_else(|| "<none>".to_string());
        tracing::error!(
            submit_seq,
            last_marker_id = last_id,
            last_marker_label = %last_label,
            host_marker_id = host_id,
            host_cmd_raw = format_args!("{host_cmd_raw:#x}"),
            host_label = %host_label,
            clamp_hits = self.diag.clamp_hit_count(),
            device_lost = self.diag.is_device_lost(),
            "vk gpu hang diagnostics"
        );
        if host_cmd_raw != 0 {
            for (marker_id, label) in self.diag.recent_for_cmd(host_cmd_raw, host_id, 32) {
                tracing::error!(
                    cmd_raw = format_args!("{host_cmd_raw:#x}"),
                    marker_id,
                    label = %label,
                    "vk diag recent marker on host cmdlist"
                );
            }
            for (marker_id, label) in self.diag.pending_for_cmd(host_cmd_raw, host_id, last_id, 8) {
                tracing::error!(
                    cmd_raw = format_args!("{host_cmd_raw:#x}"),
                    marker_id,
                    label = %label,
                    "vk diag pending marker on host cmdlist"
                );
            }
        }
        if host_id > 0 && last_id > host_id {
            let end = last_id.min(host_id.saturating_add(8));
            for next_id in (host_id + 1)..=end {
                let next_label = self
                    .diag
                    .label_for(next_id)
                    .unwrap_or_else(|| "<unknown>".to_string());
                tracing::error!(
                    marker_id = next_id,
                    label = %next_label,
                    "vk diag pending marker after host breadcrumb"
                );
            }
        }
        for tap in self.diag.collect_indirect_taps(host_id, host_cmd_raw) {
            let [x, y, z] = tap.words;
            let va = self.describe_va(tap.arg_va);
            tracing::error!(
                marker_id = tap.marker_id,
                cmd_raw = format_args!("{:#x}", tap.cmd_raw),
                kind = tap.kind,
                arg_va = format_args!("{:#x}", tap.arg_va),
                va = %va,
                arg_off = format_args!("{:#x}", tap.arg_offset),
                max = tap.max_count,
                raw = format_args!("[{x:#x}, {y:#x}, {z:#x}]"),
                dec = format_args!("[{x}, {y}, {z}]"),
                "vk diag indirect tap"
            );
        }
        self.dump_bound_section(host_id);
        self.dump_submit_section();
        if let Some(cp) = self.ext_diag_checkpoints.as_ref() {
            self.dump_queue_checkpoints(cp, "graphics", &self.graphics_queue);
            let compute_distinct = self.compute_queue.family != self.graphics_queue.family
                || self.compute_queue.index != self.graphics_queue.index;
            if compute_distinct {
                self.dump_queue_checkpoints(cp, "compute", &self.compute_queue);
            }
            let copy_distinct = (self.copy_queue.family != self.graphics_queue.family
                || self.copy_queue.index != self.graphics_queue.index)
                && (self.copy_queue.family != self.compute_queue.family
                    || self.copy_queue.index != self.compute_queue.index);
            if copy_distinct {
                self.dump_queue_checkpoints(cp, "copy", &self.copy_queue);
            }
        }
        if fault && let Some(fault_ext) = self.ext_device_fault.as_ref() {
            self.dump_device_fault_info(fault_ext);
        }
    }

    pub(super) fn dump_queue_checkpoints(
        &self,
        cp: &ash::nv::device_diagnostic_checkpoints::Device,
        queue_name: &str,
        slot: &QueueSlot,
    ) {
        let guard = match slot.queue.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => {
                tracing::error!(
                    queue = queue_name,
                    "vk gpu hang diagnostics: queue busy; checkpoints skipped"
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
            let id = entry.p_checkpoint_marker as usize as u32;
            let label = self
                .diag
                .label_for(id)
                .unwrap_or_else(|| "<unknown>".to_string());
            tracing::error!(
                queue = queue_name,
                stage = ?entry.stage,
                marker_id = id,
                label = %label,
                "vk diag checkpoint"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DumpPlan, gate_action};
    use larp_gpu_abi::{FenceHandle, HangGate, HangLatch, HangReason};

    fn plan_for(latch: &HangLatch, reason: HangReason, lost: bool) -> DumpPlan {
        gate_action(latch.gate(reason), reason, lost)
    }

    #[test]
    fn thousand_device_lost_gates_collapse_to_one_dump_one_notice() {
        let latch = HangLatch::new();
        let (mut full, mut notices, mut silent) = (0, 0, 0);
        for _ in 0..1000 {
            let plan = plan_for(&latch, HangReason::DeviceLost, true);
            match (plan.full, plan.notice) {
                (true, None) => {
                    assert!(plan.fault);
                    full += 1;
                }
                (false, Some(1)) => {
                    assert!(!plan.fault);
                    notices += 1;
                }
                (false, None) => {
                    assert!(!plan.fault);
                    silent += 1;
                }
                other => panic!("unexpected plan shape: {other:?}"),
            }
        }
        assert_eq!((full, notices, silent), (1, 1, 998));
    }

    #[test]
    fn stall_and_error_skip_fault_unless_lost() {
        let stall = HangReason::Stall {
            fence: FenceHandle::from_parts(1, 1),
            value: 7,
        };
        let quiet = gate_action(HangGate::Dump, stall, false);
        assert_eq!(
            quiet,
            DumpPlan {
                full: true,
                fault: false,
                notice: None
            }
        );
        assert!(gate_action(HangGate::Dump, stall, true).fault);
        assert!(!gate_action(HangGate::Dump, HangReason::Error, false).fault);
        assert!(gate_action(HangGate::Dump, HangReason::Error, true).fault);
    }

    #[test]
    fn device_lost_always_requests_fault_manual_only_when_lost() {
        assert!(gate_action(HangGate::Dump, HangReason::DeviceLost, false).fault);
        assert!(gate_action(HangGate::Dump, HangReason::DeviceLost, true).fault);
        assert!(!gate_action(HangGate::Dump, HangReason::Manual, false).fault);
        assert!(gate_action(HangGate::Dump, HangReason::Manual, true).fault);
    }

    #[test]
    fn notice_and_silent_never_dump() {
        let notice = gate_action(
            HangGate::Notice { suppressed: 3 },
            HangReason::DeviceLost,
            true,
        );
        assert_eq!(
            notice,
            DumpPlan {
                full: false,
                fault: false,
                notice: Some(3)
            }
        );
        let silent = gate_action(HangGate::Silent, HangReason::Error, true);
        assert_eq!(
            silent,
            DumpPlan {
                full: false,
                fault: false,
                notice: None
            }
        );
    }

    #[test]
    fn independent_latches_are_isolated() {
        let a = HangLatch::new();
        let b = HangLatch::new();
        assert!(plan_for(&a, HangReason::DeviceLost, true).full);
        assert!(a.lost_latched());
        assert!(!b.lost_latched());
        assert_eq!(plan_for(&a, HangReason::DeviceLost, true).notice, Some(1));
        assert!(plan_for(&b, HangReason::DeviceLost, true).full);
        assert_eq!(plan_for(&b, HangReason::DeviceLost, true).notice, Some(1));
    }
}

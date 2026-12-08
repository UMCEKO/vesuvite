#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum OpKind {
    #[default]
    None,
    Draw,
    DrawIndexed,
    Dispatch,
    DispatchMesh,
    ExecIndirect,
    IndirectDirect,
    BuildAs,
    DepthPlane,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BoundSnap {
    pub op: OpKind,
    pub gfx_pso: u32,
    pub compute_pso: u32,
    pub rt0: u64,
    pub rt_count: u8,
    pub depth: u64,
    pub extent: (u32, u32),
    pub frame_set: u8,
    pub arg_va: u64,
    pub arg_off: u64,
    pub max_count: u32,
}

impl BoundSnap {
    pub fn op_label(op: OpKind) -> &'static str {
        match op {
            OpKind::None => "none",
            OpKind::Draw => "draw",
            OpKind::DrawIndexed => "draw_indexed",
            OpKind::Dispatch => "dispatch",
            OpKind::DispatchMesh => "dispatch_mesh",
            OpKind::ExecIndirect => "execute_indirect",
            OpKind::IndirectDirect => "indirect_direct",
            OpKind::BuildAs => "build_as",
            OpKind::DepthPlane => "depth_plane",
        }
    }
}

impl std::fmt::Display for BoundSnap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "op={} gfx_pso={} compute_pso={} rt0={:#x} rt_count={} depth={:#x} extent={}x{} frame_set={}",
            Self::op_label(self.op),
            self.gfx_pso,
            self.compute_pso,
            self.rt0,
            self.rt_count,
            self.depth,
            self.extent.0,
            self.extent.1,
            self.frame_set,
        )?;
        if self.arg_va != 0 || self.max_count != 0 {
            write!(
                f,
                " arg_va={:#x} arg_off={:#x} max_count={}",
                self.arg_va, self.arg_off, self.max_count
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{BREADCRUMB_RING_SIZE, BreadcrumbEntry, BreadcrumbTracker};
    use super::*;
    use ash::vk;
    use std::collections::HashSet;
    use std::ptr;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};

    const ALL_OPS: [OpKind; 9] = [
        OpKind::None,
        OpKind::Draw,
        OpKind::DrawIndexed,
        OpKind::Dispatch,
        OpKind::DispatchMesh,
        OpKind::ExecIndirect,
        OpKind::IndirectDirect,
        OpKind::BuildAs,
        OpKind::DepthPlane,
    ];

    fn tracker_with_bound_ring(bound_ring: Vec<(u32, BoundSnap)>) -> BreadcrumbTracker {
        BreadcrumbTracker {
            next_id: AtomicU32::new(1),
            last_submitted_id: AtomicU32::new(0),
            last_submit_seq: AtomicU64::new(0),
            device_lost: AtomicBool::new(false),
            ring: Mutex::new(vec![BreadcrumbEntry::default(); 1]),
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
            bound_ring: Mutex::new(bound_ring),
        }
    }

    fn sample_snap(op: OpKind) -> BoundSnap {
        BoundSnap {
            op,
            gfx_pso: 12,
            compute_pso: 0,
            rt0: 0xABCD,
            rt_count: 3,
            depth: 0x1234,
            extent: (1920, 1080),
            frame_set: 2,
            arg_va: 0,
            arg_off: 0,
            max_count: 0,
        }
    }

    #[test]
    fn op_labels_are_non_empty_and_distinct() {
        let mut seen = HashSet::new();
        for op in ALL_OPS {
            let label = BoundSnap::op_label(op);
            assert!(!label.is_empty(), "{op:?} has empty label");
            assert!(seen.insert(label), "{op:?} label {label:?} is not distinct");
        }
        assert_eq!(seen.len(), ALL_OPS.len());
    }

    #[test]
    fn record_bound_returns_exact_snap_for_matching_id() {
        let tracker = tracker_with_bound_ring(vec![(0, BoundSnap::default()); BREADCRUMB_RING_SIZE]);
        let snap = sample_snap(OpKind::DrawIndexed);
        tracker.record_bound(42, snap);
        assert_eq!(tracker.bound_for(42), Some(snap));
        assert_eq!(tracker.bound_for(43), None);
    }

    #[test]
    fn bound_for_zero_id_is_none() {
        let tracker = tracker_with_bound_ring(vec![(0, BoundSnap::default()); BREADCRUMB_RING_SIZE]);
        tracker.record_bound(0, sample_snap(OpKind::Draw));
        assert_eq!(tracker.bound_for(0), None);
    }

    #[test]
    fn bound_for_rejects_wrap_aliased_stale_id() {
        let tracker = tracker_with_bound_ring(vec![(0, BoundSnap::default()); BREADCRUMB_RING_SIZE]);
        let id = 7u32;
        let aliased = id + BREADCRUMB_RING_SIZE as u32;
        let first = sample_snap(OpKind::Draw);
        let second = sample_snap(OpKind::Dispatch);
        tracker.record_bound(id, first);
        assert_eq!(tracker.bound_for(aliased), None);
        tracker.record_bound(aliased, second);
        assert_eq!(tracker.bound_for(aliased), Some(second));
        assert_eq!(tracker.bound_for(id), None);
    }

    #[test]
    fn empty_bound_ring_is_noop_when_breadcrumbs_disabled() {
        let tracker = tracker_with_bound_ring(Vec::new());
        tracker.record_bound(5, sample_snap(OpKind::Draw));
        assert_eq!(tracker.bound_for(5), None);
    }

    #[test]
    fn display_omits_arg_fields_without_indirect_args() {
        let text = sample_snap(OpKind::Draw).to_string();
        assert_eq!(
            text,
            "op=draw gfx_pso=12 compute_pso=0 rt0=0xabcd rt_count=3 depth=0x1234 extent=1920x1080 frame_set=2"
        );
    }

    #[test]
    fn display_appends_arg_fields_when_present() {
        let snap = BoundSnap {
            arg_va: 0x7000_0000,
            arg_off: 0x40,
            max_count: 9,
            ..sample_snap(OpKind::ExecIndirect)
        };
        assert_eq!(
            snap.to_string(),
            "op=execute_indirect gfx_pso=12 compute_pso=0 rt0=0xabcd rt_count=3 depth=0x1234 extent=1920x1080 frame_set=2 arg_va=0x70000000 arg_off=0x40 max_count=9"
        );
        let count_only = BoundSnap {
            max_count: 1,
            ..sample_snap(OpKind::ExecIndirect)
        };
        assert!(count_only.to_string().ends_with("arg_va=0x0 arg_off=0x0 max_count=1"));
    }
}

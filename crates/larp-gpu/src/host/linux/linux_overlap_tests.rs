use std::sync::Arc;

use super::{
    CopyRegionBatcher, CopySyncInput, CopySyncPlan, HostList, SyncConfig, UploadRingState,
    can_sweep_retired, intern_pipeline_name, plan_copy_sync, resolve_sync_config,
    retire_present_lag, sparse_needs_copy_bridge,
};
use larp_gpu_abi::{BufferId, CmdListHandle, CopyBufferRegion};

#[test]
fn frame_latency_defaults_and_slot_clamping() {
    assert_eq!(
        resolve_sync_config(None, None, 2, false, false),
        SyncConfig { frame_latency: 0, no_late_signal: false, sync_backs: false, sync_mapped: false }
    );
    assert_eq!(resolve_sync_config(None, None, 3, false, false).frame_latency, 0);
    assert_eq!(resolve_sync_config(None, None, 1, false, false).frame_latency, 0);
    assert_eq!(resolve_sync_config(None, None, 0, false, false).frame_latency, 0);
    assert_eq!(resolve_sync_config(Some("1"), None, 2, false, false).frame_latency, 1);
    assert_eq!(resolve_sync_config(Some("1"), None, 1, false, false).frame_latency, 0);
    assert_eq!(resolve_sync_config(Some("2"), None, 3, false, false).frame_latency, 2);
    assert_eq!(resolve_sync_config(Some("2"), None, 2, false, false).frame_latency, 1);
    assert_eq!(resolve_sync_config(Some("2"), None, 1, false, false).frame_latency, 0);
    assert_eq!(resolve_sync_config(Some("9"), None, 4, false, false).frame_latency, 2);
    assert_eq!(resolve_sync_config(Some("0"), None, 3, false, false).frame_latency, 0);
}

#[test]
fn frame_latency_forced_zero_under_capture_or_sync_submit() {
    assert_eq!(resolve_sync_config(Some("2"), None, 3, true, false).frame_latency, 0);
    assert_eq!(resolve_sync_config(Some("1"), None, 3, false, true).frame_latency, 0);
    assert_eq!(resolve_sync_config(None, Some("ring"), 3, true, false).frame_latency, 0);
    assert_eq!(resolve_sync_config(None, Some("present1"), 3, false, true).frame_latency, 0);
    assert_eq!(resolve_sync_config(None, Some("backs,ring"), 3, true, true).frame_latency, 0);
}

#[test]
fn frame_latency_matches_abi_seam_before_slot_clamp() {
    for lat in [None, Some(""), Some("bad"), Some("0"), Some("1"), Some("2"), Some("9")] {
        for mode in [None, Some(""), Some("present1"), Some("backs,ring"), Some("nolatesig")] {
            let requested = larp_gpu_abi::requested_frame_latency(lat, mode);
            for slots in 0..=4u32 {
                assert_eq!(
                    resolve_sync_config(lat, mode, slots, false, false).frame_latency,
                    requested.min(slots.saturating_sub(1))
                );
            }
        }
    }
}

#[test]
fn frame_latency_invalid_env_falls_back_to_sync_mode_alias() {
    assert_eq!(resolve_sync_config(Some("bad"), Some("present1"), 3, false, false).frame_latency, 1);
    assert_eq!(resolve_sync_config(Some("  "), Some("ring"), 3, false, false).frame_latency, 2);
    assert_eq!(resolve_sync_config(Some("-1"), Some("ring"), 2, false, false).frame_latency, 1);
    assert_eq!(resolve_sync_config(Some("bad"), None, 3, false, false).frame_latency, 0);
}

#[test]
fn frame_latency_comma_separated_modes_keep_flags_and_latency() {
    assert_eq!(
        resolve_sync_config(None, Some("backs,present1"), 3, false, false),
        SyncConfig { frame_latency: 1, no_late_signal: false, sync_backs: true, sync_mapped: false }
    );
    assert_eq!(
        resolve_sync_config(None, Some("nolatesig,ring"), 3, false, false),
        SyncConfig { frame_latency: 2, no_late_signal: true, sync_backs: true, sync_mapped: true }
    );
    assert_eq!(
        resolve_sync_config(None, Some(" mapped , present1 ,, "), 3, false, false),
        SyncConfig { frame_latency: 1, no_late_signal: false, sync_backs: false, sync_mapped: true }
    );
    assert_eq!(
        resolve_sync_config(None, Some("backs,ring"), 2, false, false),
        SyncConfig { frame_latency: 1, no_late_signal: false, sync_backs: true, sync_mapped: false }
    );
    assert_eq!(
        resolve_sync_config(None, Some("both,ring"), 3, true, false),
        SyncConfig { frame_latency: 0, no_late_signal: false, sync_backs: true, sync_mapped: true }
    );
}

#[test]
fn readback_submits_settle_inline_whenever_frames_overlap() {
    assert!(!resolve_sync_config(None, None, 3, false, false).settles_backs());
    assert!(!resolve_sync_config(Some("0"), None, 3, false, false).settles_backs());
    assert!(resolve_sync_config(Some("1"), None, 3, false, false).settles_backs());
    assert!(resolve_sync_config(Some("2"), None, 3, false, false).settles_backs());
    assert!(resolve_sync_config(None, Some("ring"), 3, false, false).settles_backs());
    assert!(resolve_sync_config(None, Some("backs"), 3, false, false).settles_backs());
    assert!(resolve_sync_config(None, Some("both"), 3, false, false).settles_backs());
    assert!(!resolve_sync_config(None, Some("mapped"), 3, false, false).settles_backs());
    assert!(!resolve_sync_config(Some("1"), None, 1, false, false).settles_backs());
    assert!(!resolve_sync_config(Some("1"), None, 3, true, false).settles_backs());
}

#[test]
fn frame_latency_precedence_legacy_aliases_and_orthogonal_flags() {
    assert_eq!(resolve_sync_config(None, Some("present0"), 3, false, false).frame_latency, 0);
    assert_eq!(resolve_sync_config(None, Some("present1"), 3, false, false).frame_latency, 1);
    assert_eq!(resolve_sync_config(None, Some("ring"), 3, false, false).frame_latency, 2);
    assert_eq!(resolve_sync_config(Some(""), Some("present0"), 3, false, false).frame_latency, 0);
    assert_eq!(resolve_sync_config(Some("0"), Some("ring"), 3, false, false).frame_latency, 0);
    assert_eq!(resolve_sync_config(Some("2"), Some("present0"), 3, false, false).frame_latency, 2);

    let with_nolatesig = resolve_sync_config(Some("1"), Some("nolatesig"), 3, false, false);
    assert_eq!(
        with_nolatesig,
        SyncConfig { frame_latency: 1, no_late_signal: true, sync_backs: true, sync_mapped: true }
    );
    let with_backs = resolve_sync_config(Some("2"), Some("backs"), 3, false, false);
    assert_eq!(
        with_backs,
        SyncConfig { frame_latency: 2, no_late_signal: false, sync_backs: true, sync_mapped: false }
    );
    let with_mapped = resolve_sync_config(None, Some("mapped"), 2, false, false);
    assert_eq!(
        with_mapped,
        SyncConfig { frame_latency: 0, no_late_signal: false, sync_backs: false, sync_mapped: true }
    );
    let combined = resolve_sync_config(Some("2"), Some("present0,nolatesig"), 3, false, false);
    assert_eq!(
        combined,
        SyncConfig { frame_latency: 2, no_late_signal: true, sync_backs: true, sync_mapped: true }
    );
}

#[test]
fn retire_present_lag_never_drops_below_slots_or_two() {
    assert_eq!(retire_present_lag(0), 2);
    assert_eq!(retire_present_lag(1), 2);
    assert_eq!(retire_present_lag(2), 2);
    assert_eq!(retire_present_lag(3), 3);
    assert_eq!(retire_present_lag(4), 4);
}

#[test]
fn upload_ring_reuses_completed_slices_and_handles_wrap_and_oversize() {
    let mut ring = UploadRingState::new(1024);
    assert!(ring.reserve(0, 2048).is_none());

    let r1 = ring.reserve(0, 300).expect("first slice fits");
    assert_eq!(r1.offset, 0);
    assert_eq!(r1.consumed, 512);
    assert_eq!(ring.used, 0);

    ring.commit(r1, 10);
    assert_eq!(ring.used, 512);

    let r2 = ring.reserve(0, 400).expect("second slice fits");
    assert_eq!(r2.offset, 512);
    ring.commit(r2, 11);
    assert_eq!(ring.used, 1024);
    assert!(ring.reserve(10, 600).is_none());

    let r3 = ring.reserve(10, 400).expect("reclaimed first slice wraps to 0");
    assert_eq!(r3.offset, 0);
    ring.commit(r3, 12);

    let r4 = ring.reserve(12, 1024).expect("idle ring resets to 0");
    assert_eq!(r4.offset, 0);
    assert_eq!(ring.head, 0);
    assert_eq!(ring.used, 0);
}

#[test]
fn note_pipeline_interns_and_deduplicates_without_duplicating_entries() {
    let a = intern_pipeline_name("ps_test_dedup_a");
    let a2 = intern_pipeline_name("ps_test_dedup_a");
    assert!(Arc::ptr_eq(&a, &a2));

    let list = HostList::new(CmdListHandle::from_parts(1, 1));
    list.note_pipeline("ps_test_dedup_a");
    list.note_pipeline("ps_test_dedup_b");
    list.note_pipeline("ps_test_dedup_a");
    list.note_pipeline("ps_test_dedup_b");
    assert_eq!(list.pipeline_names(), vec!["ps_test_dedup_a", "ps_test_dedup_b"]);
}

#[test]
fn copy_region_batcher_groups_consecutive_pairs_and_preserves_order() {
    let d1 = BufferId::from_parts(1, 1);
    let d2 = BufferId::from_parts(2, 1);
    let s1 = BufferId::from_parts(3, 1);
    let s2 = BufferId::from_parts(4, 1);

    let mut empty_batches = Vec::new();
    let mut empty = CopyRegionBatcher::new();
    let mut push_empty = |d, s, r: &[CopyBufferRegion]| empty_batches.push((d, s, r.to_vec()));
    empty.push(d1, s1, CopyBufferRegion { dst_offset: 0, src_offset: 0, size: 0 }, &mut push_empty);
    empty.flush(&mut push_empty);
    assert!(empty_batches.is_empty());

    let r_a = CopyBufferRegion { dst_offset: 0, src_offset: 64, size: 128 };
    let r_b = CopyBufferRegion { dst_offset: 256, src_offset: 192, size: 64 };
    let r_c = CopyBufferRegion { dst_offset: 32, src_offset: 0, size: 32 };
    let r_d = CopyBufferRegion { dst_offset: 512, src_offset: 320, size: 256 };
    let r_e = CopyBufferRegion { dst_offset: 1024, src_offset: 0, size: 48 };
    let r_f = CopyBufferRegion { dst_offset: 1024, src_offset: 64, size: 48 };

    let mut batches = Vec::new();
    let mut batcher = CopyRegionBatcher::new();
    let mut emit = |d, s, r: &[CopyBufferRegion]| batches.push((d, s, r.to_vec()));
    batcher.push(d1, s1, r_a, &mut emit);
    batcher.push(d2, s2, CopyBufferRegion { dst_offset: 0, src_offset: 0, size: 0 }, &mut emit);
    batcher.push(d1, s1, r_b, &mut emit);
    batcher.push(d2, s1, r_c, &mut emit);
    batcher.push(d1, s1, r_d, &mut emit);
    batcher.push(d1, s2, r_e, &mut emit);
    batcher.flush(&mut emit);
    batcher.push(d1, s2, r_f, &mut emit);
    batcher.flush(&mut emit);

    assert_eq!(
        batches,
        vec![
            (d1, s1, vec![r_a, r_b]),
            (d2, s1, vec![r_c]),
            (d1, s1, vec![r_d]),
            (d1, s2, vec![r_e]),
            (d1, s2, vec![r_f]),
        ]
    );
}

#[test]
fn copy_sync_plan_enforces_sparse_prior_gfx_inter_phase_and_empty_invariants() {
    let empty = plan_copy_sync(CopySyncInput {
        phase_count: 0,
        sparse_sent: 5,
        sparse_waited: 2,
        prior_gfx_value: 10,
        has_unwaited_copy: true,
    });
    assert_eq!(
        empty,
        CopySyncPlan {
            submit_copy: false,
            wait_sparse: None,
            wait_prior_gfx: None,
            leading_waw_barrier: false,
            inter_phase_barrier: false,
            gfx_wait_copy: false,
        }
    );
    assert_eq!(empty.combined_gfx_wait(), None);

    let cold = plan_copy_sync(CopySyncInput {
        phase_count: 1,
        sparse_sent: 0,
        sparse_waited: 0,
        prior_gfx_value: 0,
        has_unwaited_copy: false,
    });
    assert_eq!(
        cold,
        CopySyncPlan {
            submit_copy: true,
            wait_sparse: None,
            wait_prior_gfx: None,
            leading_waw_barrier: false,
            inter_phase_barrier: false,
            gfx_wait_copy: true,
        }
    );
    assert_eq!(cold.combined_gfx_wait(), None);

    let back_to_back_cold = plan_copy_sync(CopySyncInput {
        phase_count: 1,
        sparse_sent: 0,
        sparse_waited: 0,
        prior_gfx_value: 0,
        has_unwaited_copy: true,
    });
    assert_eq!(
        back_to_back_cold,
        CopySyncPlan {
            submit_copy: true,
            wait_sparse: None,
            wait_prior_gfx: None,
            leading_waw_barrier: true,
            inter_phase_barrier: false,
            gfx_wait_copy: true,
        }
    );
    assert_eq!(back_to_back_cold.combined_gfx_wait(), None);

    let sparse_only = plan_copy_sync(CopySyncInput {
        phase_count: 1,
        sparse_sent: 4,
        sparse_waited: 2,
        prior_gfx_value: 0,
        has_unwaited_copy: false,
    });
    assert_eq!(sparse_only.wait_sparse, Some(4));
    assert_eq!(sparse_only.wait_prior_gfx, None);
    assert_eq!(sparse_only.combined_gfx_wait(), Some(4));
    assert!(!sparse_only.leading_waw_barrier);
    assert!(!sparse_only.inter_phase_barrier);
    assert!(sparse_only.gfx_wait_copy);

    let sparse_already_waited = plan_copy_sync(CopySyncInput {
        phase_count: 1,
        sparse_sent: 4,
        sparse_waited: 4,
        prior_gfx_value: 9,
        has_unwaited_copy: false,
    });
    assert_eq!(sparse_already_waited.wait_sparse, None);
    assert_eq!(sparse_already_waited.wait_prior_gfx, Some(9));
    assert_eq!(sparse_already_waited.combined_gfx_wait(), Some(9));
    assert!(!sparse_already_waited.leading_waw_barrier);

    let multi_phase_sparse_ahead = plan_copy_sync(CopySyncInput {
        phase_count: 2,
        sparse_sent: 12,
        sparse_waited: 4,
        prior_gfx_value: 10,
        has_unwaited_copy: true,
    });
    assert!(multi_phase_sparse_ahead.submit_copy);
    assert_eq!(multi_phase_sparse_ahead.wait_sparse, Some(12));
    assert_eq!(multi_phase_sparse_ahead.wait_prior_gfx, Some(10));
    assert_eq!(multi_phase_sparse_ahead.combined_gfx_wait(), Some(12));
    assert!(multi_phase_sparse_ahead.leading_waw_barrier);
    assert!(multi_phase_sparse_ahead.inter_phase_barrier);
    assert!(multi_phase_sparse_ahead.gfx_wait_copy);

    let three_phases_gfx_ahead = plan_copy_sync(CopySyncInput {
        phase_count: 3,
        sparse_sent: 7,
        sparse_waited: 4,
        prior_gfx_value: 10,
        has_unwaited_copy: false,
    });
    assert_eq!(three_phases_gfx_ahead.combined_gfx_wait(), Some(10));
    assert!(!three_phases_gfx_ahead.leading_waw_barrier);
    assert!(three_phases_gfx_ahead.inter_phase_barrier);
    assert!(three_phases_gfx_ahead.gfx_wait_copy);
}

#[test]
fn can_sweep_retired_requires_both_gfx_and_copy_timelines() {
    assert!(can_sweep_retired(0, 0, 0, 0));
    assert!(can_sweep_retired(5, 0, 5, 0));
    assert!(!can_sweep_retired(5, 3, 5, 2));
    assert!(!can_sweep_retired(5, 3, 4, 3));
    assert!(!can_sweep_retired(5, 3, 4, 2));
    assert!(can_sweep_retired(5, 3, 5, 3));
    assert!(can_sweep_retired(5, 3, 8, 6));
}

#[test]
fn sparse_needs_copy_bridge_triggers_only_for_unwaited_copy_work() {
    assert!(!sparse_needs_copy_bridge(0, 0));
    assert!(!sparse_needs_copy_bridge(4, 4));
    assert!(!sparse_needs_copy_bridge(3, 4));
    assert!(sparse_needs_copy_bridge(1, 0));
    assert!(sparse_needs_copy_bridge(5, 4));
}

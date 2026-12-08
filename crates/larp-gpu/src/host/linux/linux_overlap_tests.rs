use std::sync::Arc;

use super::{
    CardFetchLayout, CopyRegionBatcher, CopySyncInput, CopySyncPlan, FenceSettleTarget, GfxSubmitInput, GfxSubmitPlan, HostList,
    InFlightQueue, InFlightSubmit, OwnedBuffer, PreBatch, SettleMode, StagedGfx, SubmitSource, SubmitTally,
    SyncConfig, UploadRingState, backs_span, can_sweep_retired, compose_gfx_batch,
    compute_drain_target, drain_failed_flight_state, drain_failed_signals_and_gpu_writes, drain_ready,
    fence_after_in_queue, find_fence_settle_target, intern_pipeline_name, land_back_rows, match_exact_in_flight_at,
    needs_readback_settle, plan_card_fetch_entries, plan_copy_sync, plan_gfx_submit, plan_pre_batch, plan_settle,
    release_lock_then_settle, resolve_sync_config, retire_present_lag, retire_ready, route_late_signal,
    scan_range_hazard, sparse_needs_copy_bridge, take_late_met_exact,
};
use crate::queue::Written;
use larp_gpu_abi::{BufferId, CmdListHandle, CopyBufferRegion, DEFAULT_FRAME_LATENCY, QueueKind};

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
fn readback_submits_settle_only_on_explicit_sync_mode() {
    assert!(!resolve_sync_config(None, None, 3, false, false).settles_backs());
    assert!(!resolve_sync_config(Some("0"), None, 3, false, false).settles_backs());
    assert!(!resolve_sync_config(Some("1"), None, 3, false, false).settles_backs());
    assert!(!resolve_sync_config(Some("2"), None, 3, false, false).settles_backs());
    assert!(!resolve_sync_config(None, Some("ring"), 3, false, false).settles_backs());
    assert!(!resolve_sync_config(None, Some("present1"), 3, false, false).settles_backs());
    assert!(resolve_sync_config(None, Some("backs"), 3, false, false).settles_backs());
    assert!(resolve_sync_config(None, Some("both"), 3, false, false).settles_backs());
    assert!(resolve_sync_config(None, Some("nolatesig"), 3, false, false).settles_backs());
    assert!(resolve_sync_config(Some("2"), Some("backs"), 3, false, false).settles_backs());
    assert!(!resolve_sync_config(None, Some("mapped"), 3, false, false).settles_backs());
    assert!(!resolve_sync_config(Some("1"), None, 1, false, false).settles_backs());
    assert!(!resolve_sync_config(Some("1"), None, 3, true, false).settles_backs());
    assert!(resolve_sync_config(Some("1"), Some("backs"), 3, true, false).settles_backs());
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

fn gfx_input(wait_copy: bool, track_gfx_work: bool) -> GfxSubmitInput {
    GfxSubmitInput {
        queue: QueueKind::Graphics,
        cur: 7,
        after: 0,
        pending_copy: 3,
        waited_copy: 1,
        wait_copy,
        track_gfx_work,
    }
}

#[test]
fn async_gfx_submit_neither_waits_on_copy_nor_holds_the_copy_queue() {
    let plan = plan_gfx_submit(gfx_input(false, false));
    assert_eq!(
        plan,
        GfxSubmitPlan {
            next: 8,
            wait_timeline: Some(7),
            wait_copy_value: None,
            new_gfx_submitted: None,
            new_waited_copy: None,
            after_clamped: false,
        }
    );
    let copy = plan_copy_sync(CopySyncInput {
        phase_count: 1,
        sparse_sent: 0,
        sparse_waited: 0,
        prior_gfx_value: 6,
        has_unwaited_copy: true,
    });
    assert_eq!(copy.wait_prior_gfx, Some(6));
}

#[test]
fn tracked_gfx_submit_absorbs_pending_copy_and_is_waited_by_copy() {
    let plan = plan_gfx_submit(gfx_input(true, true));
    assert_eq!(plan.next, 8);
    assert_eq!(plan.wait_timeline, Some(7));
    assert_eq!(plan.wait_copy_value, Some(3));
    assert_eq!(plan.new_gfx_submitted, Some(8));
    assert_eq!(plan.new_waited_copy, Some(3));
    let caught_up = plan_gfx_submit(GfxSubmitInput { waited_copy: 3, ..gfx_input(true, true) });
    assert_eq!(caught_up.wait_copy_value, None);
    assert_eq!(caught_up.new_waited_copy, None);
    assert_eq!(caught_up.new_gfx_submitted, Some(8));
    let copy = plan_copy_sync(CopySyncInput {
        phase_count: 1,
        sparse_sent: 0,
        sparse_waited: 0,
        prior_gfx_value: plan.new_gfx_submitted.unwrap(),
        has_unwaited_copy: false,
    });
    assert_eq!(copy.wait_prior_gfx, Some(8));
    assert!(copy.gfx_wait_copy);
    let off_graphics = plan_gfx_submit(GfxSubmitInput { queue: QueueKind::Compute, ..gfx_input(true, true) });
    assert_eq!(off_graphics.wait_copy_value, None);
    assert_eq!(off_graphics.new_gfx_submitted, None);
    assert_eq!(off_graphics.new_waited_copy, None);
}

#[test]
fn async_submit_leaves_copy_wait_for_the_next_tracked_submit() {
    let async_plan = plan_gfx_submit(gfx_input(false, false));
    assert_eq!(async_plan.new_waited_copy, None);
    let tracked = plan_gfx_submit(GfxSubmitInput { cur: async_plan.next, ..gfx_input(true, true) });
    assert_eq!(tracked.next, 9);
    assert_eq!(tracked.wait_copy_value, Some(3));
    assert_eq!(tracked.new_waited_copy, Some(3));
    assert_eq!(tracked.new_gfx_submitted, Some(9));
}

#[test]
fn consecutive_graphics_submits_wait_on_the_timeline_tail() {
    let plan = plan_gfx_submit(gfx_input(false, false));
    assert_eq!(plan.wait_timeline, Some(7));
    assert_eq!(plan.next, 8);
    assert!(!plan.after_clamped);
    assert_eq!(plan.wait_copy_value, None);
    let chained = plan_gfx_submit(GfxSubmitInput { cur: plan.next, ..gfx_input(false, false) });
    assert_eq!(chained.wait_timeline, Some(8));
    assert_eq!(chained.next, 9);
}

#[test]
fn gfx_submit_waits_on_both_copy_and_timeline() {
    let plan = plan_gfx_submit(GfxSubmitInput { pending_copy: 5, waited_copy: 2, ..gfx_input(true, false) });
    assert_eq!(plan.wait_timeline, Some(7));
    assert_eq!(plan.wait_copy_value, Some(5));
    assert_eq!(plan.new_waited_copy, Some(5));
    assert_eq!(plan.new_gfx_submitted, None);
    let caught_up = plan_gfx_submit(GfxSubmitInput { pending_copy: 5, waited_copy: 5, ..gfx_input(true, false) });
    assert_eq!(caught_up.wait_timeline, Some(7));
    assert_eq!(caught_up.wait_copy_value, None);
}

#[test]
fn first_submit_has_no_timeline_wait() {
    let first = plan_gfx_submit(GfxSubmitInput { cur: 0, ..gfx_input(false, false) });
    assert_eq!(first.wait_timeline, None);
    assert_eq!(first.next, 1);
    assert!(!first.after_clamped);
    let first_with_copy = plan_gfx_submit(GfxSubmitInput { cur: 0, pending_copy: 4, waited_copy: 0, ..gfx_input(true, true) });
    assert_eq!(first_with_copy.wait_timeline, None);
    assert_eq!(first_with_copy.wait_copy_value, Some(4));
    assert_eq!(first_with_copy.new_gfx_submitted, Some(1));
}

#[test]
fn off_graphics_submit_still_waits_on_the_timeline_tail() {
    for queue in [QueueKind::Compute, QueueKind::Copy] {
        let plan = plan_gfx_submit(GfxSubmitInput { queue, ..gfx_input(true, true) });
        assert_eq!(plan.wait_timeline, Some(7), "{queue:?}");
        assert_eq!(plan.wait_copy_value, None, "{queue:?}");
        assert_eq!(plan.new_gfx_submitted, None, "{queue:?}");
    }
}

#[test]
fn after_within_cur_does_not_clamp() {
    for after in [1u64, 3, 6, 7] {
        let plan = plan_gfx_submit(GfxSubmitInput { after, ..gfx_input(false, false) });
        assert_eq!(plan.wait_timeline, Some(7), "after={after}");
        assert!(!plan.after_clamped, "after={after}");
        assert_eq!(plan.next, 8, "after={after}");
    }
}

#[test]
fn after_beyond_cur_is_clamped_and_never_waits_on_its_own_signal() {
    for (cur, after) in [(0u64, 1u64), (0, 99), (7, 8), (7, 100), (1, u64::MAX)] {
        let plan = plan_gfx_submit(GfxSubmitInput { cur, after, ..gfx_input(false, false) });
        let ctx = format!("cur={cur} after={after}");
        assert!(plan.after_clamped, "{ctx}");
        assert_eq!(plan.wait_timeline, (cur > 0).then_some(cur), "{ctx}");
        assert_eq!(plan.next, cur + 1, "{ctx}");
        assert!(plan.wait_timeline.is_none_or(|w| w < plan.next), "{ctx}");
    }
}

#[test]
fn gfx_submit_wait_is_always_below_next_across_cur_after_sweep() {
    for queue in [QueueKind::Graphics, QueueKind::Compute, QueueKind::Copy] {
        for cur in 0..12u64 {
            for after in 0..16u64 {
                for (wait_copy, track) in [(false, false), (true, false), (true, true)] {
                    let plan = plan_gfx_submit(GfxSubmitInput { queue, cur, after, wait_copy, track_gfx_work: track, ..gfx_input(false, false) });
                    let ctx = format!("{queue:?} cur={cur} after={after} wait_copy={wait_copy} track={track}");
                    assert_eq!(plan.next, cur + 1, "{ctx}");
                    assert_eq!(plan.after_clamped, after > cur, "{ctx}");
                    assert_eq!(plan.wait_timeline, (cur > 0).then_some(cur), "{ctx}");
                    assert!(plan.wait_timeline.is_none_or(|w| w < plan.next), "{ctx}");
                }
            }
        }
    }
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

fn cmd(n: u32) -> CmdListHandle {
    CmdListHandle::from_parts(n, 1)
}

#[test]
fn plan_pre_batch_merges_only_without_copy_wait() {
    assert_eq!(plan_pre_batch(0, false, false), PreBatch::Empty);
    assert_eq!(plan_pre_batch(0, true, false), PreBatch::Empty);
    assert_eq!(plan_pre_batch(0, false, true), PreBatch::Empty);
    assert_eq!(plan_pre_batch(2, false, false), PreBatch::Merge);
    assert_eq!(plan_pre_batch(2, true, false), PreBatch::Separate);
    assert_eq!(plan_pre_batch(2, false, true), PreBatch::Separate);
    assert_eq!(plan_pre_batch(2, true, true), PreBatch::Separate);
}

#[test]
fn compose_gfx_batch_orders_staged_side_lists_behind() {
    let (pre0, pre1, side, list0, list1, behind) = (cmd(10), cmd(11), cmd(12), cmd(13), cmd(14), cmd(15));
    assert_eq!(
        compose_gfx_batch(&[pre0, pre1], Some(side), [list0, list1], Some(behind), None),
        vec![pre0, pre1, side, list0, list1, behind]
    );
    assert_eq!(compose_gfx_batch(&[], Some(side), [list0, list1], Some(behind), None), vec![side, list0, list1, behind]);
    assert_eq!(
        compose_gfx_batch(&[pre0, pre1], None, [list0, list1], Some(behind), None),
        vec![pre0, pre1, list0, list1, behind]
    );
    assert_eq!(
        compose_gfx_batch(&[pre0, pre1], Some(side), [list0, list1], None, None),
        vec![pre0, pre1, side, list0, list1]
    );
    assert_eq!(compose_gfx_batch(&[pre0, pre1], Some(side), [], Some(behind), None), vec![pre0, pre1, side, behind]);
    assert_eq!(compose_gfx_batch(&[], None, [], None, None), Vec::<CmdListHandle>::new());
}

#[test]
fn compose_gfx_batch_places_card_fetch_strictly_last() {
    let (pre0, pre1, side, list0, list1, behind, fetch) =
        (cmd(10), cmd(11), cmd(12), cmd(13), cmd(14), cmd(15), cmd(16));
    assert_eq!(
        compose_gfx_batch(&[pre0, pre1], Some(side), [list0, list1], Some(behind), Some(fetch)),
        vec![pre0, pre1, side, list0, list1, behind, fetch]
    );
    assert_eq!(
        compose_gfx_batch(&[pre0], None, [list0], None, Some(fetch)),
        vec![pre0, list0, fetch]
    );
    assert_eq!(compose_gfx_batch(&[], None, [], None, Some(fetch)), vec![fetch]);
    let without = compose_gfx_batch(&[pre0], Some(side), [list0], Some(behind), None);
    let with = compose_gfx_batch(&[pre0], Some(side), [list0], Some(behind), Some(fetch));
    assert_eq!(with.len(), without.len() + 1);
    assert_eq!(&with[..without.len()], &without[..]);
    assert_eq!(with.last(), Some(&fetch));
}

#[test]
fn merged_staged_work_becomes_tracked_and_copy_waits_it() {
    let merged = plan_gfx_submit(GfxSubmitInput { pending_copy: 3, waited_copy: 3, ..gfx_input(true, true) });
    assert_eq!(merged.wait_copy_value, None);
    assert_eq!(merged.new_waited_copy, None);
    assert_eq!(merged.new_gfx_submitted, Some(merged.next));
    let copy = plan_copy_sync(CopySyncInput {
        phase_count: 1,
        sparse_sent: 0,
        sparse_waited: 0,
        prior_gfx_value: merged.next,
        has_unwaited_copy: false,
    });
    assert_eq!(copy.wait_prior_gfx, Some(merged.next));
}

#[test]
fn separate_staged_submit_leaves_copy_wait_to_main() {
    let staged = plan_gfx_submit(GfxSubmitInput { pending_copy: 5, waited_copy: 2, ..gfx_input(false, false) });
    assert_eq!(staged.wait_copy_value, None);
    assert_eq!(staged.new_waited_copy, None);
    assert_eq!(staged.new_gfx_submitted, None);
    let main = plan_gfx_submit(GfxSubmitInput { cur: staged.next, pending_copy: 5, waited_copy: 2, ..gfx_input(true, true) });
    assert_eq!(main.wait_copy_value, Some(5));
    assert_eq!(main.new_waited_copy, Some(5));
    assert_eq!(main.new_gfx_submitted, Some(main.next));
}

#[test]
fn plan_settle_matrix() {
    for sync_submit in [false, true] {
        for has_dump in [false, true] {
            for readback in [false, true] {
                assert_eq!(plan_settle(true, sync_submit, has_dump, readback), SettleMode::PerList);
            }
        }
    }
    for readback in [false, true] {
        assert_eq!(plan_settle(false, true, false, readback), SettleMode::Inline);
        assert_eq!(plan_settle(false, false, true, readback), SettleMode::Inline);
        assert_eq!(plan_settle(false, true, true, readback), SettleMode::Inline);
    }
    assert_eq!(plan_settle(false, false, false, true), SettleMode::Reaped);
    assert_eq!(plan_settle(false, false, false, false), SettleMode::Async);
}

#[test]
fn readback_settle_is_async_at_any_latency_unless_a_sync_mode_asks() {
    assert_eq!(DEFAULT_FRAME_LATENCY, 0);
    let mut overlapped_async = 0usize;
    for lat in [None, Some("0"), Some("1"), Some("2")] {
        for mode in [None, Some("ring"), Some("backs"), Some("both"), Some("mapped"), Some("nolatesig")] {
            for slots in [1u32, 3] {
                let cfg = resolve_sync_config(lat, mode, slots, false, false);
                let explicit = matches!(mode, Some("backs" | "both" | "nolatesig"));
                let ctx = format!("lat={lat:?} mode={mode:?} slots={slots}");
                assert_eq!(cfg.settles_backs(), explicit, "{ctx}");
                let readback = needs_readback_settle(cfg, true, false);
                assert_eq!(readback, explicit, "{ctx}");
                let want = if explicit { SettleMode::Reaped } else { SettleMode::Async };
                assert_eq!(plan_settle(false, false, false, readback), want, "{ctx}");
                if !explicit && cfg.frame_latency > 0 {
                    overlapped_async += 1;
                }
                let mapped = needs_readback_settle(cfg, false, true);
                assert_eq!(mapped, matches!(mode, Some("both" | "mapped" | "nolatesig")), "{ctx}");
            }
        }
    }
    assert!(overlapped_async > 0);
    let idle = resolve_sync_config(None, None, 3, false, false);
    assert_eq!(plan_settle(false, false, false, needs_readback_settle(idle, false, false)), SettleMode::Async);
}

fn flight(fence_val: u64, submission: u64) -> InFlightSubmit {
    InFlightSubmit { fence_val, submission, ..InFlightSubmit::default() }
}

fn back(n: u32, dst: usize, layout: [usize; 3]) -> (OwnedBuffer, usize, [usize; 3]) {
    (OwnedBuffer::new(BufferId::from_parts(800 + n, 1)), dst, layout)
}

fn queue_of(entries: Vec<InFlightSubmit>) -> InFlightQueue {
    InFlightQueue { entries: entries.into(), ..InFlightQueue::default() }
}

#[test]
fn backs_span_covers_last_row_exactly() {
    assert_eq!(backs_span(80, 1, 128), 80);
    assert_eq!(backs_span(16, 1, 128), 16);
    assert_eq!(backs_span(100, 3, 128), 356);
    assert_eq!(backs_span(256, 2, 256), 512);
    assert_eq!(backs_span(0, 3, 128), 0);
    assert_eq!(backs_span(100, 0, 128), 0);
    assert_eq!(backs_span(0, 0, 0), 0);
    assert_eq!(backs_span(usize::MAX, 2, usize::MAX), usize::MAX);
}

#[test]
fn land_back_rows_reads_256_aligned_source_rows_into_title_pitch() {
    let mut calls = Vec::new();
    let span = land_back_rows(0x1000, [100, 3, 128], |s, d, n| calls.push((s, d, n)));
    assert_eq!(calls, vec![(0, 0x1000, 100), (256, 0x1080, 100), (512, 0x1100, 100)]);
    assert_eq!(span, 356);
    let (_, last_dst, last_len) = *calls.last().unwrap();
    assert_eq!(last_dst + last_len, 0x1000 + span);

    for (row, want_src_pitch) in [(80usize, 256usize), (16, 256), (256, 256), (257, 512)] {
        let mut rows = Vec::new();
        let span = land_back_rows(0x2000, [row, 2, 1024], |s, d, n| rows.push((s, d, n)));
        assert_eq!(rows, vec![(0, 0x2000, row), (want_src_pitch, 0x2400, row)], "row={row}");
        assert_eq!(span, 1024 + row);
    }

    let mut single = Vec::new();
    assert_eq!(land_back_rows(0x3000, [80, 1, 128], |s, d, n| single.push((s, d, n))), 80);
    assert_eq!(single, vec![(0, 0x3000, 80)]);
    single.clear();
    assert_eq!(land_back_rows(0x3000, [16, 1, 128], |s, d, n| single.push((s, d, n))), 16);
    assert_eq!(single, vec![(0, 0x3000, 16)]);

    let mut none = 0usize;
    assert_eq!(land_back_rows(0x4000, [0, 4, 128], |_, _, _| none += 1), 0);
    assert_eq!(land_back_rows(0x4000, [64, 0, 128], |_, _, _| none += 1), 0);
    assert_eq!(none, 0);
}

#[test]
fn route_late_signal_prefers_newest_entry_then_active_reap_then_refuses() {
    let mut idle = InFlightQueue::default();
    assert!(!route_late_signal(&mut idle, 0xf0, 1));
    assert!(idle.reaping_signals.is_empty());

    let mut reaping = InFlightQueue { reaping: true, ..InFlightQueue::default() };
    assert!(route_late_signal(&mut reaping, 0xf0, 2));
    assert_eq!(reaping.reaping_signals, vec![(0xf0, 2)]);

    let mut busy = queue_of(vec![flight(10, 1), flight(11, 2)]);
    busy.reaping = true;
    assert!(route_late_signal(&mut busy, 0xf0, 3));
    assert!(busy.entries[0].signals.is_empty());
    assert_eq!(busy.entries[1].signals, vec![(0xf0, 3)]);
    assert!(busy.reaping_signals.is_empty());
}

#[test]
fn drain_ready_pops_completed_entries_in_fifo_order_with_exact_back_ranges() {
    let mut e1 = flight(10, 1);
    e1.backs.push(back(1, 0x1000, [100, 3, 128]));
    e1.writes.push((0x9000, crate::queue::Written::Value(5), 8));
    let mut e2 = flight(11, 2);
    e2.backs.push(back(2, 0x5000, [80, 1, 128]));
    let e3 = flight(12, 3);
    let mut q = queue_of(vec![e1, e2, e3]);
    q.reaping_ranges.push((0, 0xdead, 0xbeef));

    let (ready, stray) = drain_ready(&mut q, 11);
    assert_eq!(ready.iter().map(|e| e.fence_val).collect::<Vec<_>>(), vec![10, 11]);
    assert!(stray.is_empty());
    assert_eq!(q.entries.iter().map(|e| e.fence_val).collect::<Vec<_>>(), vec![12]);
    assert!(q.reaping);
    assert_eq!(q.reaping_ranges, vec![(0, 0x1000, 0x1000 + 356), (0, 0x5000, 0x5000 + 80)]);
    assert_eq!(q.reaping_writes.len(), 1);
    assert_eq!(q.reaping_writes[0].0, 0x9000);

    let mut quiet = queue_of(vec![flight(20, 4)]);
    quiet.reaping_signals.push((0xf0, 7));
    let (none, stray) = drain_ready(&mut quiet, 19);
    assert!(none.is_empty());
    assert_eq!(stray, vec![(0xf0, 7)]);
    assert!(!quiet.reaping);

    let mut mid_reap = InFlightQueue { reaping: true, ..InFlightQueue::default() };
    mid_reap.reaping_signals.push((0xf0, 8));
    let (none, stray) = drain_ready(&mut mid_reap, 100);
    assert!(none.is_empty());
    assert!(stray.is_empty());
    assert_eq!(mid_reap.reaping_signals, vec![(0xf0, 8)]);
}

#[derive(Debug, PartialEq)]
enum ReapEv {
    Land(u64, usize),
    Signal(usize, u64),
    Retired(u64, u64),
}

#[test]
fn retire_ready_lands_backs_before_entry_and_trailing_signals() {
    use std::sync::Mutex;

    let mut e1 = flight(10, 1);
    e1.backs.push(back(3, 0x1000, [100, 3, 128]));
    e1.signals.push((0xa0, 1));
    let mut e2 = flight(11, 2);
    e2.backs.push(back(4, 0x2000, [16, 1, 128]));
    e2.signals.push((0xb0, 2));
    let in_flight = Mutex::new(queue_of(vec![e1, e2]));
    let ready = {
        let mut q = in_flight.lock().unwrap();
        let (ready, stray) = drain_ready(&mut q, 11);
        assert!(stray.is_empty());
        ready
    };
    let log = std::cell::RefCell::new(Vec::new());
    let (recycles, poke) = retire_ready(
        &in_flight,
        ready,
        |entry| {
            let mut q = in_flight.lock().unwrap();
            assert!(q.reaping);
            for &(_, dst, [row, rows, pitch]) in &entry.backs {
                let end = dst + backs_span(row, rows, pitch);
                assert!(q.reaping_ranges.contains(&(0, dst, end)));
            }
            let landed: usize = entry.backs.iter().map(|b| land_back_rows(b.1, b.2, |_, _, _| {})).sum();
            log.borrow_mut().push(ReapEv::Land(entry.fence_val, landed));
            entry.backs.clear();
            if entry.fence_val == 10 {
                assert!(route_late_signal(&mut q, 0xc0, 9));
            }
        },
        |fence, value| log.borrow_mut().push(ReapEv::Signal(fence, value)),
        |fence_val, submission| log.borrow_mut().push(ReapEv::Retired(fence_val, submission)),
    );
    assert!(recycles.is_empty());
    assert!(poke);
    assert_eq!(
        log.into_inner(),
        vec![
            ReapEv::Land(10, 356),
            ReapEv::Signal(0xa0, 1),
            ReapEv::Retired(10, 1),
            ReapEv::Land(11, 16),
            ReapEv::Signal(0xb0, 2),
            ReapEv::Retired(11, 2),
            ReapEv::Signal(0xc0, 9),
        ]
    );
    let q = in_flight.lock().unwrap();
    assert!(!q.reaping);
    assert!(q.reaping_ranges.is_empty());
    assert!(q.reaping_writes.is_empty());
    assert!(q.reaping_signals.is_empty());
}

#[test]
fn fence_settle_targets_only_the_submission_carrying_the_signal() {
    const F: usize = 0xf0;
    assert_eq!(find_fence_settle_target(&InFlightQueue::default(), F, 1, 0x5000), FenceSettleTarget::None);

    let mut e1 = flight(10, 1);
    e1.signals.push((F, 1));
    let mut e2 = flight(11, 2);
    e2.signals.push((F, 2));
    e2.signals.push((0xe0, 9));
    let e3 = flight(12, 3);
    let mut q = queue_of(vec![e1, e2, e3]);
    assert_eq!(find_fence_settle_target(&q, F, 1, 0), FenceSettleTarget::WaitReaped(10));
    assert_eq!(find_fence_settle_target(&q, F, 2, 0), FenceSettleTarget::WaitReaped(11));
    assert_eq!(find_fence_settle_target(&q, 0xe0, 3, 0), FenceSettleTarget::WaitReaped(11));
    assert_eq!(find_fence_settle_target(&q, F, 3, 0), FenceSettleTarget::WaitIdle);
    assert_eq!(find_fence_settle_target(&q, 0xd0, 1, 0), FenceSettleTarget::WaitIdle);
    q.reaping = true;
    assert_eq!(find_fence_settle_target(&q, F, 2, 0), FenceSettleTarget::WaitReaped(11));
    assert_eq!(find_fence_settle_target(&q, F, 3, 0), FenceSettleTarget::WaitReaping);

    let reaping_only = InFlightQueue { reaping: true, ..InFlightQueue::default() };
    assert_eq!(find_fence_settle_target(&reaping_only, F, 1, 0x5000), FenceSettleTarget::WaitReaping);

    let w = crate::queue::Written::Value(4);
    let mut a = flight(20, 4);
    a.writes.push((0x4ff8, w, 8));
    let mut b = flight(21, 5);
    b.writes.push((0x4ffc, w, 8));
    let mut c = flight(22, 6);
    c.writes.push((0x5008, w, 8));
    let writes = queue_of(vec![a, b, c]);
    assert_eq!(find_fence_settle_target(&writes, F, 4, 0x5000), FenceSettleTarget::WaitReaped(21));
    assert_eq!(find_fence_settle_target(&writes, F, 4, 0), FenceSettleTarget::WaitIdle);
    assert_eq!(find_fence_settle_target(&writes, F, 4, 0x4ff8), FenceSettleTarget::WaitReaped(21));
}

#[test]
fn release_lock_then_settle_frees_the_lock_before_the_settle_wait() {
    use std::sync::Mutex;
    use std::sync::mpsc;

    let lock = Mutex::new(());
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let lock = &lock;
    std::thread::scope(|s| {
        let submitter = s.spawn(move || {
            let guard = lock.lock().unwrap();
            let mut settled = false;
            release_lock_then_settle(guard, || {
                entered_tx.send(()).unwrap();
                go_rx.recv().unwrap();
                settled = true;
            });
            settled
        });
        entered_rx.recv().unwrap();
        let other = lock.try_lock().expect("execute_lock must be free while the submitter settles");
        drop(other);
        go_tx.send(()).unwrap();
        assert!(submitter.join().unwrap());
    });
    assert!(lock.try_lock().is_ok());
}

#[test]
fn range_hazard_covers_exact_back_span_and_reaping_ranges() {
    let mut e = flight(5, 1);
    e.backs.push(back(5, 0x1000, [100, 3, 128]));
    let q = queue_of(vec![e]);
    assert_eq!(scan_range_hazard(&q, None, 0x1000 + 355, 0x1000 + 356, (0, false)), (5, false));
    assert_eq!(scan_range_hazard(&q, None, 0x1000 + 356, 0x2000, (0, false)), (0, false));
    assert_eq!(scan_range_hazard(&q, None, 0x0f00, 0x1000, (0, false)), (0, false));
    assert_eq!(scan_range_hazard(&q, None, 0x1100, 0x1100, (0, false)), (0, false));
    assert_eq!(scan_range_hazard(&q, None, 0x1000, 0x1010, (7, false)), (7, false));

    let mut reaping = InFlightQueue { reaping: true, ..InFlightQueue::default() };
    reaping.reaping_ranges.push((0, 0x3000, 0x3100));
    reaping.reaping_ranges.push((0xabc, 0x4000, 0x4100));
    assert_eq!(scan_range_hazard(&reaping, None, 0x30f0, 0x3200, (0, false)), (0, true));
    assert_eq!(scan_range_hazard(&reaping, None, 0x3100, 0x3200, (0, false)), (0, false));
    assert_eq!(scan_range_hazard(&reaping, Some(0xabc), 0x4000, 0x4010, (0, false)), (0, false));
    assert_eq!(scan_range_hazard(&reaping, None, 0x4000, 0x4010, (0, false)), (0, true));
    reaping.reaping = false;
    assert_eq!(scan_range_hazard(&reaping, None, 0x30f0, 0x3200, (0, false)), (0, false));
}

#[test]
fn drain_target_waits_on_the_frame_latency_ring_slot() {
    assert_eq!(compute_drain_target(0, false, Some(9), [1, 2, 3], 0), Some(9));
    assert_eq!(compute_drain_target(0, false, None, [1, 2, 3], 0), None);
    assert_eq!(compute_drain_target(2, true, Some(9), [1, 2, 3], 0), Some(9));
    assert_eq!(compute_drain_target(1, true, None, [1, 2, 3], 0), None);
    assert_eq!(compute_drain_target(1, false, Some(9), [9, 7, 8], 0), Some(8));
    assert_eq!(compute_drain_target(1, false, Some(9), [6, 9, 8], 1), Some(6));
    assert_eq!(compute_drain_target(2, false, Some(9), [9, 7, 8], 0), Some(7));
    assert_eq!(compute_drain_target(2, false, Some(9), [6, 7, 9], 2), Some(6));
    assert_eq!(compute_drain_target(1, false, Some(9), [9, 7, 0], 0), None);
    assert_eq!(compute_drain_target(2, false, Some(9), [9, 0, 8], 0), None);

    for fl in 0..=3u32 {
        for capture in [false, true] {
            for submitted in [None, Some(5u64)] {
                for cur in 0..3usize {
                    for ring in [[0u64, 0, 0], [4, 0, 6], [1, 2, 3], [0, 7, 0]] {
                        let old = if capture || fl == 0 {
                            submitted
                        } else if fl == 1 {
                            let prev = ring[(cur + 2) % 3];
                            (prev > 0).then_some(prev)
                        } else {
                            let prev2 = ring[(cur + 1) % 3];
                            (prev2 > 0).then_some(prev2)
                        };
                        assert_eq!(compute_drain_target(fl, capture, submitted, ring, cur), old);
                    }
                }
            }
        }
    }
}

#[test]
fn staged_gfx_is_fifo_and_take_empties() {
    let staged = StagedGfx::new();
    assert!(staged.is_empty());
    let (a, b, c) = (cmd(21), cmd(22), cmd(23));
    staged.push(a);
    staged.push(b);
    staged.push(c);
    assert!(!staged.is_empty());
    assert_eq!(staged.take(), vec![a, b, c]);
    assert!(staged.is_empty());
    assert!(staged.take().is_empty());
}

#[test]
fn submit_tally_counts_per_source_and_take_resets() {
    let tally = SubmitTally::new();
    let sources = [
        (SubmitSource::Main, 1u64),
        (SubmitSource::Copy, 2),
        (SubmitSource::Staged, 3),
        (SubmitSource::Present, 4),
        (SubmitSource::Wait, 5),
        (SubmitSource::Bridge, 6),
        (SubmitSource::Sparse, 7),
        (SubmitSource::Other, 8),
    ];
    for (source, count) in sources {
        for _ in 0..count {
            tally.note(source);
        }
    }
    let taken = tally.take();
    for (source, count) in sources {
        assert_eq!(taken[source as usize], count, "{source:?}");
    }
    assert_eq!(tally.take(), [0; SubmitSource::N]);
}

mod refresh_batch {
    use std::sync::{Arc, Mutex};

    use super::super::{Gathered, LinuxStep, RefreshBatch, RunGathered, WIDE_FROM};
    use crate::askwhy::{Ask, Who};
    use crate::shadow::Shadow;
    use larp_gpu_abi::BufferId;

    type Ops = Vec<(bool, usize, usize)>;

    #[derive(Debug, PartialEq)]
    enum Ev {
        Run(usize, Ops),
        Title(&'static str),
    }

    fn shadows(n: u32) -> Vec<Arc<Shadow>> {
        (0..n).map(|i| Arc::new(Shadow::pieces(BufferId::from_parts(900 + i, 1), 0x10_0000 + u64::from(i) * 0x1_0000, 0x1_0000))).collect()
    }

    fn id(s: &Arc<Shadow>) -> usize {
        Arc::as_ptr(s) as usize
    }

    fn refresh(s: &Arc<Shadow>, at: usize) -> LinuxStep {
        LinuxStep::Refresh(s.clone(), at, 4, Ask::sizeless(Who::Fill))
    }

    fn exact(s: &Arc<Shadow>, at: usize) -> LinuxStep {
        LinuxStep::Exact(s.clone(), at, 4, Ask::sizeless(Who::Fill))
    }

    fn drive(steps: &[LinuxStep]) -> Vec<Ev> {
        let log = Arc::new(Mutex::new(Vec::new()));
        let run: RunGathered = {
            let log = log.clone();
            Arc::new(move |g: Gathered| log.lock().unwrap().push(Ev::Run(id(&g.shadow), g.ops)))
        };
        let mut batch = RefreshBatch::default();
        let mut title = |s: &LinuxStep| {
            let kind = match s {
                LinuxStep::Copy(..) => "copy",
                LinuxStep::Fill(..) => "fill",
                _ => "gpu",
            };
            log.lock().unwrap().push(Ev::Title(kind));
        };
        for step in steps {
            batch.step(step, &run, &mut title);
        }
        batch.flush(&run);
        drop(run);
        drop(title);
        Arc::try_unwrap(log).ok().unwrap().into_inner().unwrap()
    }

    #[test]
    fn refreshes_flush_before_a_copy_or_fill_and_later_ones_run_after_it() {
        let s = shadows(2);
        let (a, b) = (&s[0], &s[1]);
        let steps = [
            refresh(a, 0x10_0000),
            LinuxStep::Copy(0x2_0000, 0x3_0000, 8),
            refresh(a, 0x10_0100),
            exact(b, 0x11_0000),
            LinuxStep::Fill(0x2_0000, 0x3_0000, 8),
            refresh(b, 0x11_0100),
        ];
        let want = vec![
            Ev::Run(id(a), vec![(false, 0x10_0000, 4)]),
            Ev::Title("copy"),
            Ev::Run(id(a), vec![(false, 0x10_0100, 4)]),
            Ev::Run(id(b), vec![(true, 0x11_0000, 4)]),
            Ev::Title("fill"),
            Ev::Run(id(b), vec![(false, 0x11_0100, 4)]),
        ];
        assert_eq!(drive(&steps), want);
    }

    #[test]
    fn consecutive_steps_of_one_copy_stay_in_order_in_one_run() {
        let s = shadows(1);
        let a = &s[0];
        let steps = [refresh(a, 0x10_0000), exact(a, 0x10_0200), refresh(a, 0x10_0100)];
        let want = vec![Ev::Run(id(a), vec![(false, 0x10_0000, 4), (true, 0x10_0200, 4), (false, 0x10_0100, 4)])];
        assert_eq!(drive(&steps), want);
    }

    #[test]
    fn a_gpu_write_flushes_only_its_own_copy() {
        let s = shadows(2);
        let (a, b) = (&s[0], &s[1]);
        let steps = [refresh(a, 0x10_0000), refresh(b, 0x11_0000), LinuxStep::GpuWrite(a.clone(), 0x10_0000, 4)];
        let want = vec![
            Ev::Run(id(a), vec![(false, 0x10_0000, 4)]),
            Ev::Title("gpu"),
            Ev::Run(id(b), vec![(false, 0x11_0000, 4)]),
        ];
        assert_eq!(drive(&steps), want);
    }

    #[test]
    fn wide_flush_runs_every_copy_once_with_its_steps_in_order_before_the_next_copy_step() {
        let s = shadows(WIDE_FROM as u32 + 3);
        let mut steps = Vec::new();
        for (i, sh) in s.iter().enumerate() {
            steps.push(refresh(sh, 0x10_0000 + i * 0x1_0000));
            steps.push(exact(sh, 0x10_0800 + i * 0x1_0000));
            steps.push(refresh(sh, 0x10_0400 + i * 0x1_0000));
        }
        steps.push(LinuxStep::Copy(0x2_0000, 0x3_0000, 8));
        let log = drive(&steps);
        assert_eq!(log.last(), Some(&Ev::Title("copy")));
        let mut runs: Vec<(usize, Ops)> = log
            .into_iter()
            .filter_map(|e| if let Ev::Run(id, ops) = e { Some((id, ops)) } else { None })
            .collect();
        runs.sort_by_key(|r| r.0);
        let mut want: Vec<(usize, Ops)> = s
            .iter()
            .enumerate()
            .map(|(i, sh)| {
                let base = 0x10_0000 + i * 0x1_0000;
                (id(sh), vec![(false, base, 4), (true, base + 0x800, 4), (false, base + 0x400, 4)])
            })
            .collect();
        want.sort_by_key(|r| r.0);
        assert_eq!(runs, want);
    }
}

fn late_met_exact_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn eq_value(want: u64) -> impl Fn(u64) -> bool {
    move |v| v == want
}

#[test]
fn exact_in_flight_value_hit_returns_entry_fence_and_counts_once() {
    let _guard = late_met_exact_lock();
    let mut hit = flight(21, 2);
    hit.writes.push((0x9000, Written::Value(5), 8));
    let mut other = flight(22, 3);
    other.writes.push((0x9000, Written::Value(5), 8));
    let q = queue_of(vec![flight(20, 1), hit, other]);
    let _ = take_late_met_exact();
    assert_eq!(match_exact_in_flight_at(&q, 0x9000, 8, eq_value(5)), Some([21, 0]));
    assert_eq!(take_late_met_exact(), 1);
    assert_eq!(take_late_met_exact(), 0);
}

#[test]
fn exact_in_flight_hit_accepts_a_wider_write_but_not_a_narrower_one() {
    let _guard = late_met_exact_lock();
    let mut wide = flight(31, 1);
    wide.writes.push((0xa000, Written::Value(9), 16));
    let q = queue_of(vec![wide]);
    assert_eq!(match_exact_in_flight_at(&q, 0xa000, 8, eq_value(9)), Some([31, 0]));
    let mut narrow = flight(32, 1);
    narrow.writes.push((0xa000, Written::Value(9), 4));
    assert_eq!(match_exact_in_flight_at(&queue_of(vec![narrow]), 0xa000, 8, eq_value(9)), None);
    let _ = take_late_met_exact();
}

#[test]
fn exact_reaping_write_hit_returns_zero_without_counting() {
    let _guard = late_met_exact_lock();
    let mut q = queue_of(vec![flight(40, 1)]);
    q.reaping = true;
    q.reaping_writes.push((0xb000, Written::Value(7), 8));
    let _ = take_late_met_exact();
    assert_eq!(match_exact_in_flight_at(&q, 0xb000, 8, eq_value(7)), Some([0; 2]));
    assert_eq!(take_late_met_exact(), 0);
}

#[test]
fn exact_match_refuses_wrong_value_wrong_address_and_non_value_writes() {
    let _guard = late_met_exact_lock();
    let mut e = flight(50, 1);
    e.writes.push((0xc000, Written::Value(5), 8));
    e.writes.push((0xc100, Written::GpuTimestamp, 8));
    let mut q = queue_of(vec![e]);
    q.reaping_writes.push((0xc200, Written::Value(5), 8));
    let _ = take_late_met_exact();
    assert_eq!(match_exact_in_flight_at(&q, 0xc000, 8, eq_value(6)), None);
    assert_eq!(match_exact_in_flight_at(&q, 0xc004, 4, eq_value(5)), None);
    assert_eq!(match_exact_in_flight_at(&q, 0xd000, 8, eq_value(5)), None);
    assert_eq!(match_exact_in_flight_at(&q, 0xc100, 8, |_| true), None);
    assert_eq!(match_exact_in_flight_at(&q, 0xc200, 8, eq_value(6)), None);
    assert_eq!(match_exact_in_flight_at(&InFlightQueue::default(), 0xc000, 8, |_| true), None);
    assert_eq!(take_late_met_exact(), 0);
}

#[test]
fn exact_match_prefers_reaping_hit_over_in_flight_entry() {
    let _guard = late_met_exact_lock();
    let mut e = flight(60, 1);
    e.writes.push((0xe000, Written::Value(3), 8));
    let mut q = queue_of(vec![e]);
    q.reaping_writes.push((0xe000, Written::Value(3), 8));
    let _ = take_late_met_exact();
    assert_eq!(match_exact_in_flight_at(&q, 0xe000, 8, eq_value(3)), Some([0; 2]));
    assert_eq!(take_late_met_exact(), 0);
}

#[test]
fn fence_after_in_queue_reports_the_entry_that_signals_the_fence() {
    let mut e1 = flight(70, 1);
    e1.signals.push((0xf0, 4));
    let mut e2 = flight(71, 2);
    e2.signals.push((0xf0, 9));
    let q = queue_of(vec![e1, e2]);
    assert_eq!(fence_after_in_queue(&q, 0xf0, 4), [70, 0]);
    assert_eq!(fence_after_in_queue(&q, 0xf0, 5), [71, 0]);
    assert_eq!(fence_after_in_queue(&q, 0xf0, 9), [71, 0]);
}

#[test]
fn fence_after_in_queue_is_zero_without_a_covering_signal() {
    let mut e = flight(80, 1);
    e.signals.push((0xf0, 4));
    let q = queue_of(vec![e]);
    assert_eq!(fence_after_in_queue(&q, 0xf0, 5), [0; 2]);
    assert_eq!(fence_after_in_queue(&q, 0xf8, 1), [0; 2]);
    assert_eq!(fence_after_in_queue(&InFlightQueue::default(), 0xf0, 1), [0; 2]);
    let reaping = InFlightQueue { reaping: true, ..InFlightQueue::default() };
    assert_eq!(fence_after_in_queue(&reaping, 0xf0, 1), [0; 2]);
    let mut reaping_with_entry = queue_of(vec![flight(81, 2)]);
    reaping_with_entry.reaping = true;
    assert_eq!(fence_after_in_queue(&reaping_with_entry, 0xf0, 1), [0; 2]);
}

#[test]
fn failed_flight_drain_forwards_every_signal_and_gpu_write_then_clears_state() {
    let mut signals = vec![(0xf0, 1u64), (0xf8, 2), (0xf0, 3)];
    let mut gpu_writes = vec![("a", 0x100usize, 8usize), ("b", 0x200, 16)];
    let mut seen_signals = Vec::new();
    let mut copied = Vec::new();
    drain_failed_signals_and_gpu_writes(
        &mut signals,
        &mut gpu_writes,
        |fence, value| seen_signals.push((fence, value)),
        |s, addr, len| copied.push((*s, addr, len)),
    );
    assert_eq!(seen_signals, vec![(0xf0, 1), (0xf8, 2), (0xf0, 3)]);
    assert_eq!(copied, vec![("a", 0x100, 8), ("b", 0x200, 16)]);
    assert!(signals.is_empty());
    assert!(gpu_writes.is_empty());

    let mut fired = Vec::new();
    let mut none_copied = 0usize;
    let mut f = flight(91, 2);
    f.signals = vec![(0xf0, 1), (0xf8, 2)];
    f.writes.push((0x9000, Written::Value(5), 8));
    f.backs.push(back(3, 0x1000, [100, 3, 128]));
    drain_failed_flight_state(&mut f, |fence, value| fired.push((fence, value)), |_, _, _| none_copied += 1);
    assert_eq!(fired, vec![(0xf0, 1), (0xf8, 2)]);
    assert_eq!(none_copied, 0);
    assert!(f.signals.is_empty());
    assert!(f.gpu_writes.is_empty());
    assert!(f.writes.is_empty());
    assert!(f.backs.is_empty());
    assert!(f.texture_backs.is_empty());
    assert!(f.readback_backs.is_empty());
    assert_eq!(f.fence_val, 91);
    assert_eq!(f.submission, 2);
}

#[test]
fn failed_flight_drain_on_an_empty_flight_is_a_no_op() {
    let mut f = flight(92, 3);
    let (mut signals, mut copies) = (0usize, 0usize);
    drain_failed_flight_state(&mut f, |_, _| signals += 1, |_, _, _| copies += 1);
    assert_eq!((signals, copies), (0, 0));
    assert!(f.signals.is_empty() && f.writes.is_empty() && f.backs.is_empty());
}

type Entry = (u32, usize, usize);
type Tagged = ((u32, bool), usize, usize);

fn span_by_id(item: &(u32, bool), addr: usize, end: usize) -> Option<(usize, usize)> {
    match item.0 {
        0 => None,
        1 => Some((addr - 0x1000, end - 0x1000)),
        _ => Some((0, end - addr)),
    }
}

fn layout_of(entries: &[Tagged]) -> CardFetchLayout<(u32, bool)> {
    plan_card_fetch_entries(entries, |item| item.1, span_by_id)
}

#[test]
fn card_fetch_plan_is_empty_for_no_writes() {
    let layout = layout_of(&[]);
    assert!(layout.spans.is_empty());
    assert!(layout.unspanned.is_empty());
    assert_eq!(layout.total_bytes, 0);
}

#[test]
fn card_fetch_plan_ignores_non_carded_entries() {
    let layout = layout_of(&[((1, false), 0x1100, 0x40), ((2, false), 0x2000, 0x10)]);
    assert!(layout.spans.is_empty());
    assert!(layout.unspanned.is_empty());
    assert_eq!(layout.total_bytes, 0);
}

#[test]
fn card_fetch_plan_packs_spans_sequentially_without_touching_the_input() {
    let entries: Vec<Tagged> =
        vec![((1, true), 0x1100, 0x40), ((1, false), 0x1200, 0x99), ((2, true), 0x2000, 0x10), ((1, true), 0x1400, 0x20)];
    let before = entries.clone();
    let layout = layout_of(&entries);
    assert_eq!(entries, before);
    let got: Vec<(u32, usize, usize, usize, usize, u64)> =
        layout.spans.iter().map(|s| (s.item.0, s.addr, s.len, s.from, s.n, s.off)).collect();
    assert_eq!(got, vec![(1, 0x1100, 0x40, 0x100, 0x40, 0), (2, 0x2000, 0x10, 0, 0x10, 0x40), (1, 0x1400, 0x20, 0x400, 0x20, 0x50)]);
    assert!(layout.unspanned.is_empty());
    assert_eq!(layout.total_bytes, 0x40 + 0x10 + 0x20);
    assert_eq!(layout.total_bytes, layout.spans.iter().map(|s| s.n as u64).sum::<u64>());
    for pair in layout.spans.windows(2) {
        assert_eq!(pair[1].off, pair[0].off + pair[0].n as u64);
    }
}

#[test]
fn card_fetch_plan_routes_empty_or_missing_spans_to_unspanned() {
    let entries: Vec<Tagged> = vec![((0, true), 0x3000, 0x20), ((1, true), 0x1000, 0), ((2, true), 0x2000, 0x8)];
    let layout = layout_of(&entries);
    let unspanned: Vec<Entry> = layout.unspanned.iter().map(|(i, a, l)| (i.0, *a, *l)).collect();
    assert_eq!(unspanned, vec![(0, 0x3000, 0x20), (1, 0x1000, 0)]);
    assert_eq!(layout.spans.len(), 1);
    assert_eq!(layout.spans[0].item.0, 2);
    assert_eq!(layout.spans[0].off, 0);
    assert_eq!(layout.total_bytes, 8);
}

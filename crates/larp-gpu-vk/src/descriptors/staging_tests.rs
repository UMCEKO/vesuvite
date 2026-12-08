use super::staging::{
    MAX_KEEP_STAGING_BLOCK_BYTES, MIN_STAGING_BLOCK_BYTES, STAGING_ALIGN, StagingPlan,
    block_size_for,
};

const MIB: u64 = 1024 * 1024;

fn plan_with(sizes: &[u64]) -> StagingPlan {
    let mut plan = StagingPlan::new();
    for &s in sizes {
        plan.push_block(s);
    }
    plan
}

#[test]
fn bump_packs_aligned_allocations_into_one_block() {
    let mut plan = plan_with(&[MIN_STAGING_BLOCK_BYTES]);
    let a = plan.try_alloc(100, STAGING_ALIGN, 0).unwrap();
    plan.commit(a, 3);
    let b = plan.try_alloc(300, STAGING_ALIGN, 0).unwrap();
    plan.commit(b, 5);
    let c = plan.try_alloc(1, STAGING_ALIGN, 0).unwrap();
    plan.commit(c, 4);

    assert_eq!(
        (a.block_idx, a.offset, a.len, a.prev_cursor),
        (0, 0, 100, 0)
    );
    assert_eq!((b.block_idx, b.offset, b.prev_cursor), (0, 256, 100));
    assert_eq!((c.block_idx, c.offset, c.prev_cursor), (0, 768, 556));
    for alloc in [a, b, c] {
        assert_eq!(alloc.offset % STAGING_ALIGN, 0);
    }
    let meta = plan.blocks()[0];
    assert_eq!(meta.cursor, 769);
    assert_eq!(meta.busy_until_seq, 5);
    assert_eq!(plan.block_count(), 1);
    assert_eq!(plan.total_bytes(), MIN_STAGING_BLOCK_BYTES);
}

#[test]
fn zero_align_is_treated_as_one() {
    let mut plan = plan_with(&[MIB]);
    let a = plan.try_alloc(5, 0, 0).unwrap();
    let b = plan.try_alloc(5, 0, 0).unwrap();
    assert_eq!((a.offset, b.offset), (0, 5));
}

#[test]
fn exact_fit_succeeds_and_one_byte_more_fails() {
    let mut plan = plan_with(&[MIB]);
    assert!(plan.try_alloc(MIB + 1, STAGING_ALIGN, 0).is_none());
    assert!(plan.try_alloc(u64::MAX, STAGING_ALIGN, 0).is_none());
    let whole = plan.try_alloc(MIB, STAGING_ALIGN, 0).unwrap();
    assert_eq!(plan.blocks()[0].cursor, MIB);
    plan.rollback(whole);
    assert_eq!(plan.blocks()[0].cursor, 0);
}

#[test]
fn alignment_padding_counts_against_block_capacity() {
    let mut plan = plan_with(&[512]);
    let a = plan.try_alloc(1, STAGING_ALIGN, 0).unwrap();
    plan.commit(a, 1);
    assert!(plan.try_alloc(257, STAGING_ALIGN, 0).is_none());
    let b = plan.try_alloc(256, STAGING_ALIGN, 0).unwrap();
    assert_eq!(b.offset, 256);
}

#[test]
fn block_is_reused_only_after_its_seq_completes() {
    let mut plan = plan_with(&[MIB]);
    let a = plan.try_alloc(MIB, STAGING_ALIGN, 0).unwrap();
    plan.commit(a, 7);

    plan.retire(6);
    assert_eq!(plan.blocks()[0].cursor, MIB);
    assert_eq!(plan.blocks()[0].busy_until_seq, 7);
    assert!(plan.try_alloc(1, STAGING_ALIGN, 6).is_none());

    plan.retire(7);
    assert_eq!(plan.blocks()[0].cursor, 0);
    let b = plan.try_alloc(MIB, STAGING_ALIGN, 7).unwrap();
    assert_eq!((b.block_idx, b.offset, b.prev_cursor), (0, 0, 0));
}

#[test]
fn try_alloc_retires_completed_blocks_on_the_fly() {
    let mut plan = plan_with(&[MIB]);
    let a = plan.try_alloc(MIB, STAGING_ALIGN, 0).unwrap();
    plan.commit(a, 2);
    let b = plan.try_alloc(64, STAGING_ALIGN, 2).unwrap();
    assert_eq!((b.offset, b.prev_cursor), (0, 0));
}

#[test]
fn in_flight_block_serves_tail_allocations_and_keeps_latest_seq() {
    let mut plan = plan_with(&[MIB]);
    let a = plan.try_alloc(256, STAGING_ALIGN, 0).unwrap();
    plan.commit(a, 2);
    let b = plan.try_alloc(256, STAGING_ALIGN, 1).unwrap();
    plan.commit(b, 3);
    assert_eq!(b.offset, 256);

    plan.retire(2);
    assert_eq!(plan.blocks()[0].cursor, 512);
    plan.retire(3);
    assert_eq!(plan.blocks()[0].cursor, 0);
}

#[test]
fn uncommitted_allocation_survives_retire_and_later_alloc() {
    let mut plan = plan_with(&[MIB]);
    let a = plan.try_alloc(256, STAGING_ALIGN, 100).unwrap();
    let b = plan.try_alloc(256, STAGING_ALIGN, 100).unwrap();
    assert_eq!((a.offset, b.offset), (0, 256));
    assert_eq!(plan.blocks()[0].cursor, 512);
}

#[test]
fn growth_when_every_block_is_busy() {
    let mut plan = plan_with(&[MIN_STAGING_BLOCK_BYTES, MIN_STAGING_BLOCK_BYTES]);
    let a = plan
        .try_alloc(MIN_STAGING_BLOCK_BYTES, STAGING_ALIGN, 0)
        .unwrap();
    plan.commit(a, 10);
    let b = plan
        .try_alloc(MIN_STAGING_BLOCK_BYTES, STAGING_ALIGN, 0)
        .unwrap();
    plan.commit(b, 11);
    assert_eq!((a.block_idx, b.block_idx), (0, 1));

    assert!(plan.try_alloc(MIB, STAGING_ALIGN, 9).is_none());
    let idx = plan.push_block(block_size_for(MIB));
    assert_eq!(idx, 2);
    let c = plan.try_alloc(MIB, STAGING_ALIGN, 9).unwrap();
    plan.commit(c, 12);
    assert_eq!((c.block_idx, c.offset), (2, 0));
    assert_eq!(plan.block_count(), 3);
    assert_eq!(plan.total_bytes(), 3 * MIN_STAGING_BLOCK_BYTES);

    let d = plan.try_alloc(MIB, STAGING_ALIGN, 10).unwrap();
    assert_eq!((d.block_idx, d.offset), (0, 0));
}

#[test]
fn rollback_restores_prev_cursor_without_touching_committed_state() {
    let mut plan = plan_with(&[MIB]);
    let a = plan.try_alloc(1000, STAGING_ALIGN, 0).unwrap();
    plan.commit(a, 4);
    let before = plan.blocks()[0];

    let b = plan.try_alloc(5000, STAGING_ALIGN, 0).unwrap();
    assert_eq!(b.prev_cursor, before.cursor);
    plan.rollback(b);
    assert_eq!(plan.blocks()[0], before);

    let c = plan.try_alloc(100, STAGING_ALIGN, 0).unwrap();
    assert_eq!(c.offset, b.offset);
    assert_eq!(plan.blocks()[0].busy_until_seq, 4);
}

#[test]
fn rollback_of_first_allocation_leaves_block_idle() {
    let mut plan = plan_with(&[MIB]);
    let a = plan.try_alloc(64, STAGING_ALIGN, 0).unwrap();
    plan.rollback(a);
    let meta = plan.blocks()[0];
    assert_eq!((meta.cursor, meta.busy_until_seq), (0, 0));
}

#[test]
fn trim_idle_frees_retired_oversized_blocks_only() {
    let mut plan = plan_with(&[MIN_STAGING_BLOCK_BYTES, 64 * MIB, 8 * MIB, 16 * MIB]);
    let big = plan.try_alloc(64 * MIB, STAGING_ALIGN, 0).unwrap();
    assert_eq!(big.block_idx, 1);
    plan.commit(big, 5);
    let sixteen = plan.try_alloc(16 * MIB, STAGING_ALIGN, 0).unwrap();
    assert_eq!(sixteen.block_idx, 3);
    plan.commit(sixteen, 6);

    let mut removed = Vec::new();
    plan.trim_idle(4, MAX_KEEP_STAGING_BLOCK_BYTES, |i| removed.push(i));
    assert!(removed.is_empty());
    assert_eq!(plan.block_count(), 4);

    plan.retire(5);
    plan.trim_idle(5, MAX_KEEP_STAGING_BLOCK_BYTES, |i| removed.push(i));
    assert_eq!(removed, vec![1]);
    let sizes: Vec<u64> = plan.blocks().iter().map(|b| b.size).collect();
    assert_eq!(sizes, vec![MIN_STAGING_BLOCK_BYTES, 8 * MIB, 16 * MIB]);

    plan.retire(6);
    removed.clear();
    plan.trim_idle(6, MAX_KEEP_STAGING_BLOCK_BYTES, |i| removed.push(i));
    assert_eq!(removed, vec![2]);
    let sizes: Vec<u64> = plan.blocks().iter().map(|b| b.size).collect();
    assert_eq!(sizes, vec![MIN_STAGING_BLOCK_BYTES, 8 * MIB]);
}

#[test]
fn trim_idle_removes_in_descending_index_order_matching_vec_remove() {
    let mut plan = plan_with(&[16 * MIB, MIB, 32 * MIB, 64 * MIB]);
    let mut mirror: Vec<u64> = plan.blocks().iter().map(|b| b.size).collect();
    let mut order = Vec::new();
    plan.trim_idle(0, MAX_KEEP_STAGING_BLOCK_BYTES, |i| {
        order.push(i);
        mirror.remove(i);
    });
    assert_eq!(order, vec![3, 2, 0]);
    assert_eq!(mirror, vec![MIB]);
    let sizes: Vec<u64> = plan.blocks().iter().map(|b| b.size).collect();
    assert_eq!(sizes, mirror);
}

#[test]
fn trim_idle_keeps_oversized_block_with_pending_allocation() {
    let mut plan = plan_with(&[32 * MIB]);
    let a = plan.try_alloc(1, STAGING_ALIGN, 0).unwrap();
    let mut removed = Vec::new();
    plan.trim_idle(u64::MAX, MAX_KEEP_STAGING_BLOCK_BYTES, |i| removed.push(i));
    assert!(removed.is_empty());
    plan.rollback(a);
    plan.trim_idle(0, MAX_KEEP_STAGING_BLOCK_BYTES, |i| removed.push(i));
    assert_eq!(removed, vec![0]);
    assert_eq!(plan.block_count(), 0);
}

#[test]
fn block_size_for_rounds_up_to_power_of_two_with_floor() {
    assert_eq!(block_size_for(0), 4 * MIB);
    assert_eq!(block_size_for(1), 4 * MIB);
    assert_eq!(block_size_for(MIB), 4 * MIB);
    assert_eq!(block_size_for(4 * MIB), 4 * MIB);
    assert_eq!(block_size_for(4 * MIB + 1), 8 * MIB);
    assert_eq!(block_size_for(33 * MIB + MIB / 2), 64 * MIB);
    assert_eq!(block_size_for(64 * MIB), 64 * MIB);
}

#[test]
fn block_size_for_saturates_instead_of_overflowing() {
    assert_eq!(block_size_for(u64::MAX), u64::MAX);
    assert_eq!(block_size_for((1 << 63) + 1), (1 << 63) + 1);
    assert_eq!(block_size_for(1 << 63), 1 << 63);
}

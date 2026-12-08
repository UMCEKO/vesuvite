use super::*;

#[test]
fn show_records_handle_before_ready() {
    let handle = 0xdead_beef_0001u64;
    let title = 0x1000_2000u64;
    SHOWN.lock().unwrap_or_else(|e| e.into_inner()).remove(&handle);
    let heap = DescHeapHandle(std::num::NonZeroU64::new(1).unwrap());
    let res = show(handle, title, heap, 0);
    assert!(res.is_none());
    let entry = SHOWN.lock().unwrap_or_else(|e| e.into_inner()).remove(&handle);
    assert_eq!(entry, Some((title, None)));
    assert!(show(0, title, heap, 0).is_none());
    assert!(!SHOWN.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&0));
}

#[test]
fn temp_sub_pool_respects_async_fence_and_best_fit() {
    let mut sub = TempSubPool::new(8 << 20, 4);
    let mut retire = Vec::new();
    let b_small = PooledBuffer {
        id: BufferId::from_parts(1, 1),
        gpu: 0x1000,
        ptr: 0,
        cap: 2 << 20,
        upload: false,
    };
    let b_large = PooledBuffer {
        id: BufferId::from_parts(2, 1),
        gpu: 0x2000,
        ptr: 0,
        cap: 4 << 20,
        upload: false,
    };
    sub.release(b_large, 5, 4, &mut retire);
    sub.release(b_small, 5, 4, &mut retire);
    assert!(retire.is_empty());
    assert!(sub.take_free(1 << 20).is_none());

    sub.sweep(4, &mut retire);
    assert!(sub.take_free(1 << 20).is_none());

    sub.sweep(5, &mut retire);
    let got = sub.take_free(1 << 20).unwrap();
    assert_eq!(got.id, BufferId::from_parts(1, 1));
    let got2 = sub.take_free(3 << 20).unwrap();
    assert_eq!(got2.id, BufferId::from_parts(2, 1));
    assert_eq!(sub.cached_bytes, 0);
}

#[test]
fn note_as_fallback_counts_tlas_separately() {
    let (as0, tlas0, skip0) = (
        AS_FALLBACK_BUFFERS.load(Ordering::Relaxed),
        TLAS_FALLBACK_BUFFERS.load(Ordering::Relaxed),
        AS_BUILD_SKIPS.load(Ordering::Relaxed),
    );
    assert!(note_as_fallback(false) > as0);
    assert_eq!(TLAS_FALLBACK_BUFFERS.load(Ordering::Relaxed), tlas0);
    assert!(note_as_fallback(true) > as0 + 1);
    assert_eq!(TLAS_FALLBACK_BUFFERS.load(Ordering::Relaxed), tlas0 + 1);
    assert!(AS_FALLBACK_BUFFERS.load(Ordering::Relaxed) >= as0 + 2);
    assert!(note_as_build_skip() > skip0);
}

#[test]
fn restore_replaced_entries_never_clobbers_newer_or_resurrects_freed() {
    let (old, failed, newer) = (Arc::new(1u32), Arc::new(2u32), Arc::new(3u32));
    let mut map = BTreeMap::new();
    map.insert(7u64, failed.clone());
    assert_eq!(restore_replaced_entries(&mut map, vec![(7, old.clone(), failed.clone())]), 1);
    assert!(Arc::ptr_eq(&map[&7], &old));

    map.clear();
    assert_eq!(restore_replaced_entries(&mut map, vec![(7, old.clone(), failed.clone())]), 0);
    assert!(!map.contains_key(&7));

    map.insert(7, newer.clone());
    assert_eq!(restore_replaced_entries(&mut map, vec![(7, old.clone(), failed.clone())]), 0);
    assert!(Arc::ptr_eq(&map[&7], &newer));
}

#[test]
fn rollback_batch_preserves_concurrent_newer_and_avoids_resurrecting_unbuilt_same_batch() {
    let (old, v1, v2, newer) = (Arc::new(0u32), Arc::new(1u32), Arc::new(2u32), Arc::new(9u32));

    let mut map = BTreeMap::new();
    map.insert(10u64, newer.clone());
    let restored = restore_replaced_entries(&mut map, vec![(10, old.clone(), v1.clone())]);
    let removed_blas = rollback_created_entries(&mut map, [(10, v1.clone(), false)].into_iter());
    assert_eq!(restored, 0);
    assert!(!removed_blas);
    assert!(Arc::ptr_eq(&map[&10], &newer));

    let mut dup_map = BTreeMap::new();
    dup_map.insert(11u64, v2.clone());
    let restored_dup = restore_replaced_entries(&mut dup_map, vec![(11, v1.clone(), v2.clone())]);
    let removed_dup_blas = rollback_created_entries(
        &mut dup_map,
        [(11, v1.clone(), false), (11, v2.clone(), false)].into_iter(),
    );
    assert_eq!(restored_dup, 1);
    assert!(removed_dup_blas);
    assert!(!dup_map.contains_key(&11));

    let mut brand_new_replaced = BTreeMap::new();
    brand_new_replaced.insert(12u64, newer.clone());
    let removed_new = rollback_created_entries(&mut brand_new_replaced, [(12, v1.clone(), false)].into_iter());
    assert!(!removed_new);
    assert!(Arc::ptr_eq(&brand_new_replaced[&12], &newer));
}

#[test]
fn restore_replaced_entries_unwinds_a_chain_to_the_oldest() {
    let (v0, v1, v2) = (Arc::new(0u32), Arc::new(1u32), Arc::new(2u32));
    let mut map = BTreeMap::new();
    map.insert(9u64, v2.clone());
    let chain = vec![(9, v0.clone(), v1.clone()), (9, v1.clone(), v2.clone())];
    assert_eq!(restore_replaced_entries(&mut map, chain), 2);
    assert!(Arc::ptr_eq(&map[&9], &v0));
}

#[test]
fn displaced_structure_survives_until_holder_drops() {
    struct Flag(Arc<std::sync::atomic::AtomicBool>);
    impl Drop for Flag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }
    let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let old = Arc::new(Flag(dropped.clone()));
    let mut map = BTreeMap::new();
    map.insert(1u64, old.clone());
    let displaced = map.insert(1, Arc::new(Flag(Arc::new(std::sync::atomic::AtomicBool::new(false))))).into_iter().collect::<Vec<_>>();
    drop(old);
    let holder: Box<dyn std::any::Any + Send + Sync> = Box::new(displaced);
    assert!(!dropped.load(Ordering::SeqCst));
    drop(holder);
    assert!(dropped.load(Ordering::SeqCst));
}

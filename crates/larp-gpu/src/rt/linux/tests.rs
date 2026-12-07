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

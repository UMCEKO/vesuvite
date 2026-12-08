use super::*;

fn test_heap(count: u32) -> HostHeap {
    let mut heap = HostHeap {
        handle: DescHeapHandle(std::num::NonZeroU64::new(1).unwrap()),
        gpu: 0,
        step: 32,
        count,
        dynamic: 0,
        dynamic_base: count,
        sampler: false,
        heap_view: Default::default(),
        made: (0..count).map(|_| AtomicU64::new(0)).collect(),
        failed_key: (0..count).map(|_| AtomicU64::new(0)).collect(),
        failed_frame: (0..count).map(|_| AtomicU32::new(0)).collect(),
        written: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        kept_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        buf_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        shadow_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        buf_count: AtomicU32::new(0),
        null_writes: AtomicU32::new(0),
        write_lock: RwLock::new(()),
        slot_locks: Box::new(std::array::from_fn(|_| Mutex::new(()))),
        kept: (0..count).map(|_| Mutex::new(None)).collect(),
        dyn_slots: DynSlots::new(count, 0, 0),
        strides: None,
        shifts: None,
        buffers: Mutex::default(),
        changed: Mutex::default(),
        has_changes: std::sync::atomic::AtomicBool::new(false),
        buffer_shadows: Mutex::default(),
        inval_seq: AtomicU64::new(0),
        refresh_frame_ro: AtomicU64::new(0),
        refresh_frame_rw: AtomicU64::new(0),
    };
    let title_null = heap.title_null();
    heap.mark_written(0);
    if title_null < count {
        heap.mark_written(title_null);
    }
    let _ = &mut heap;
    heap
}

#[test]
fn mirror_if_needed_empty_slot_is_lock_free() {
    let heap = test_heap(4);
    let empty_record = [0u32; 8];
    let _held = heap.write_lock.write().unwrap();
    let _bufs = heap.buffers.lock().unwrap();
    assert!(heap.mirror_if_needed(0, empty_record.as_ptr() as u64).is_none());
}

#[test]
fn note_buffer_ignores_cbv_and_draw_re_enqueue() {
    let heap = test_heap(8);
    let cbv = View::Constant(0x20000, 256);
    heap.note_buffer(1, Some(&cbv), true);
    assert!(!heap.has_buffer_changes());
    assert!(heap.buffer_slots().is_empty());

    let buf_srv = View::Shader(0, Some([0, 1, 0, 0, 16, 0, 0, 0, 0, 0]));
    heap.note_buffer(2, Some(&buf_srv), true);
    assert!(heap.has_buffer_changes());
    assert_eq!(heap.buffer_changes(), vec![2]);
    assert!(!heap.has_buffer_changes());

    heap.note_buffer(2, Some(&buf_srv), false);
    assert!(!heap.has_buffer_changes());
    assert!(heap.buffer_changes().is_empty());
}

#[test]
fn make_from_initializes_unwritten_slot_once_on_failure() {
    let heap = test_heap(8);
    let mut record = [0u32; 8];
    let handle = record.as_mut_ptr() as u64;
    assert!(crate::descriptor::write_record(handle, View::Constant(0x20000, 256)));
    assert!(!heap.is_written(1));

    let _ = heap.make_from(1, handle, By::Write, false);
    assert!(heap.is_written(1));
    assert_eq!(heap.null_writes.load(Relaxed), 1);
    assert_eq!(heap.made_key(1), 0);

    let _ = heap.make_from(1, handle, By::Write, false);
    assert_eq!(heap.null_writes.load(Relaxed), 1);
}

#[test]
fn draw_failure_is_cached_lock_free_for_current_frame() {
    let heap = test_heap(8);
    let mut record = [0u32; 8];
    let handle = record.as_mut_ptr() as u64;
    assert!(crate::descriptor::write_record(handle, View::Constant(0x20000, 256)));

    assert!(heap.mirror_if_needed(2, handle).is_none());
    assert_eq!(heap.made_key(2), 0);
    assert!(!heap.keeps(2));
    let writes_after_first = heap.null_writes.load(Relaxed);

    let _held = heap.write_lock.write().unwrap();
    assert!(heap.mirror_if_needed(2, handle).is_none());
    assert_eq!(heap.null_writes.load(Relaxed), writes_after_first);
    drop(_held);

    heap.remake(2, handle, By::Write);
    assert_eq!(heap.failed_frame[2].load(Relaxed), 0);
}

#[test]
fn freed_unmade_buffer_slot_is_removed_from_buffer_slots() {
    let heap = test_heap(8);
    let buf_srv = View::Shader(0, Some([0, 1, 0, 0, 16, 0, 0, 0, 0, 0]));
    heap.note_buffer(3, Some(&buf_srv), true);
    assert_eq!(heap.buffer_slots(), vec![3]);

    let empty_record = [0u32; 8];
    assert!(heap.mirror_if_needed(3, empty_record.as_ptr() as u64).is_none());
    assert!(heap.buffer_slots().is_empty());
}

#[test]
fn released_dynamic_slot_is_cleared_before_it_can_be_taken_again() {
    let mut heap = test_heap(256);
    (heap.dynamic, heap.dynamic_base) = (64, 128);
    heap.dyn_slots = DynSlots::new(128, 64, 1);
    let heap = &heap;
    let image = KeptResource::Image(ImageId(std::num::NonZeroU64::new(7).unwrap()));
    let (to_release, released) = std::sync::mpsc::channel::<u32>();
    std::thread::scope(|s| {
        s.spawn(move || released.iter().for_each(|slot| heap.release(slot, 1)));
        let mut taken = 0;
        while taken < 50_000 {
            let Some(slot) = heap.dynamic(1) else {
                std::hint::spin_loop();
                continue;
            };
            assert!(!heap.keeps(slot), "slot {slot} taken again before its release cleared it");
            heap.keep(slot, Some(image.clone()));
            to_release.send(slot).unwrap();
            taken += 1;
        }
        drop(to_release);
    });
    assert_eq!(heap.dyn_slots.free_count(), 63);
    assert!((129..192).all(|slot| !heap.keeps(slot)));
}

#[test]
fn compact_vulkan_view_heap_layout_reserves_128k_singles_without_overlap() {
    let view_slots = 524_288u32;
    assert!(view_slots <= 524_288);
    let (singles, staged) = region_sizes(view_slots);
    let end = title_end(view_slots);
    assert_eq!(singles, SINGLES);
    assert_eq!(singles, 131_072);
    assert_eq!(staged, 4_096);
    assert_eq!(end, 389_118);
    let title_null = end;
    let dynamic_base = end + 1;
    let staged_base = dynamic_base + singles;
    let slots_end = staged_base + staged;
    let limit = view_slots - 1;
    assert!(title_null < dynamic_base);
    assert_eq!(dynamic_base + singles, staged_base);
    assert_eq!(slots_end, limit);
    assert!(limit < view_slots);
    assert_eq!(end + 1 + singles + staged + 1, view_slots);
    assert_eq!(title_end(PORTABLE_VIEWS), 606_782);
}

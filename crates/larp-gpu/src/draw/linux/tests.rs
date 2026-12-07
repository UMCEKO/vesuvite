use super::*;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

#[repr(align(32))]
#[derive(Clone, Copy)]
struct AlignedSlot([u32; 8]);

fn write_cbv(handle: u64, addr: u64, size: u32) {
    let desc = [addr as u32, (addr >> 32) as u32, size, 0];
    crate::descriptor::create_cbv(std::ptr::null(), std::ptr::from_ref(&desc), handle);
}

#[test]
fn set_pipeline_resets_quad_mask() {
    let mut state = State::default();
    state.set_quad_mask(0x0000_ffff_0000_ffff);
    assert_eq!(state.quad_mask, Some(0x0000_ffff_0000_ffff));
    assert_eq!(state.quad_bits(1), 0b0101);
    state.set_pipeline(0x1234 as This);
    assert_eq!(state.pipeline, 0x1234);
    assert_eq!(state.quad_mask, None);
    assert_eq!(state.quad_bits(1), 0xf);
}

#[test]
fn cross_thread_descriptor_slot_rewrite_invalidates_only_affected_table() {
    let mut backing = vec![AlignedSlot([0u32; 8]); 32];
    let mut vh = crate::descriptor::test_view_heap();
    vh.start = backing.as_mut_ptr() as u64;
    let made: Arc<Vec<AtomicU64>> = Arc::new((0..32).map(|_| AtomicU64::new(0)).collect());
    let keeps: Arc<Vec<AtomicBool>> = Arc::new((0..32).map(|_| AtomicBool::new(false)).collect());

    let h2 = vh.handle(2).unwrap();
    let h3 = vh.handle(3).unwrap();
    let h10 = vh.handle(10).unwrap();
    let h11 = vh.handle(11).unwrap();
    let h20 = vh.handle(20).unwrap();
    write_cbv(h2, 0x4000_0000, 256);
    write_cbv(h3, 0x4000_1000, 256);
    write_cbv(h10, 0x5000_0000, 256);
    write_cbv(h11, 0x5000_1000, 256);
    for slot in [2usize, 3, 10, 11] {
        let k = record_key(vh.handle(slot as u32).unwrap());
        assert_ne!(k, 0);
        made[slot].store(k, Ordering::Release);
        keeps[slot].store(true, Ordering::Release);
    }

    let seq0 = crate::descriptor::stage::seq();
    let ended0 = crate::descriptor::ended_count();
    let opened0 = crate::bufobj::opened();
    let slots = vec![
        CachedSlot {
            dst_slot: 2,
            record_key: record_key(h2),
            made_key: made[2].load(Ordering::Acquire),
            addr_start: 0x4000_0000,
            addr_end: 0x4000_0100,
            flags: SLOT_CHECK_HOST | SLOT_KEEPS | SLOT_BUFFER,
        },
        CachedSlot {
            dst_slot: 3,
            record_key: record_key(h3),
            made_key: made[3].load(Ordering::Acquire),
            addr_start: 0x4000_1000,
            addr_end: 0x4000_1100,
            flags: SLOT_CHECK_HOST | SLOT_KEEPS | SLOT_BUFFER,
        },
        CachedSlot {
            dst_slot: 10,
            record_key: record_key(h10),
            made_key: made[10].load(Ordering::Acquire),
            addr_start: 0x5000_0000,
            addr_end: 0x5000_0100,
            flags: SLOT_CHECK_HOST | SLOT_KEEPS | SLOT_BUFFER,
        },
        CachedSlot {
            dst_slot: 11,
            record_key: record_key(h11),
            made_key: made[11].load(Ordering::Acquire),
            addr_start: 0x5000_1000,
            addr_end: 0x5000_1100,
            flags: SLOT_CHECK_HOST | SLOT_KEEPS | SLOT_BUFFER,
        },
    ];
    let mut table_a = BuiltTable {
        version: 1,
        words_start: 0,
        words_len: 2,
        slots_start: 0,
        slots_len: 2,
        built_seq: seq0,
        built_ended: ended0,
        built_opened: opened0,
        has_resource_views: false,
        has_addr_deps: true,
        has_buffers: true,
    };
    let mut table_b = BuiltTable {
        version: 2,
        words_start: 2,
        words_len: 2,
        slots_start: 2,
        slots_len: 2,
        built_seq: seq0,
        built_ended: ended0,
        built_opened: opened0,
        has_resource_views: false,
        has_addr_deps: true,
        has_buffers: true,
    };

    let made_w = Arc::clone(&made);
    let keeps_w = Arc::clone(&keeps);
    std::thread::spawn(move || {
        write_cbv(h20, 0x6000_0000, 256);
        made_w[20].store(record_key(h20), Ordering::Release);
        keeps_w[20].store(true, Ordering::Release);
        write_cbv(h10, 0x5000_2000, 256);
        made_w[10].store(record_key(h10), Ordering::Release);
        crate::descriptor::stage::changed(0x9000_0000, 0x9000_1000);
    })
    .join()
    .unwrap();

    let seq1 = crate::descriptor::stage::seq();
    assert!(validate_built_table_with(
        &slots,
        &mut table_a,
        seq1,
        ended0,
        opened0,
        |s| vh.handle(s),
        |s| Some((made[s as usize].load(Ordering::Acquire), keeps[s as usize].load(Ordering::Acquire))),
    ));
    assert!(!validate_built_table_with(
        &slots,
        &mut table_b,
        seq1,
        ended0,
        opened0,
        |s| vh.handle(s),
        |s| Some((made[s as usize].load(Ordering::Acquire), keeps[s as usize].load(Ordering::Acquire))),
    ));

    let made_w2 = Arc::clone(&made);
    let keeps_w2 = Arc::clone(&keeps);
    std::thread::spawn(move || {
        made_w2[2].store(0, Ordering::Release);
        keeps_w2[2].store(false, Ordering::Release);
    })
    .join()
    .unwrap();

    assert!(!validate_built_table_with(
        &slots,
        &mut table_a,
        seq1,
        ended0,
        opened0,
        |s| vh.handle(s),
        |s| Some((made[s as usize].load(Ordering::Acquire), keeps[s as usize].load(Ordering::Acquire))),
    ));
}

#[test]
fn dirty_skip_flags_track_root_and_input_mutations() {
    let mut state = State::default();
    state.last_bind[0].valid = true;
    state.last_bind[1].valid = true;
    state.vb_bound = Some((1, 2, 3, 4));
    state.ib_bound = Some((1, 2, 3, 4));

    state.set_view(false, 0, 0x1000, 64);
    assert!(!state.last_bind[0].valid);
    assert!(state.last_bind[1].valid);
    state.last_bind[0].valid = true;
    state.set_view(false, 0, 0x1000, 64);
    assert!(state.last_bind[0].valid);

    state.set_constants(true, 1, &[7, 9], 0);
    assert!(!state.last_bind[1].valid);
    state.last_bind[1].valid = true;
    state.set_constants(true, 1, &[7, 9], 0);
    assert!(state.last_bind[1].valid);

    let vb = VertexView { address: 0x2000, size: 128, stride: 16 };
    state.set_vertex_buffers(0, &[vb]);
    assert!(state.vb_bound.is_none());
    state.vb_bound = Some((1, 2, 3, 4));
    state.set_vertex_buffers(0, &[vb]);
    assert!(state.vb_bound.is_some());
    state.clear_vertex_buffers(0, 1);
    assert!(state.vb_bound.is_none());

    let ib = IndexView { address: 0x3000, size: 64, format: 42 };
    state.set_index_buffer(Some(&ib));
    assert!(state.ib_bound.is_none());
    state.ib_bound = Some((1, 2, 3, 4));
    state.set_index_buffer(Some(&ib));
    assert!(state.ib_bound.is_some());
    state.set_index_buffer(None);
    assert!(state.ib_bound.is_none());
}

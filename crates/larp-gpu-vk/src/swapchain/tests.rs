use super::*;

fn dummy_entry(sem_count: usize) -> SwapchainEntry {
    SwapchainEntry {
        vk_swapchain: Some(vk::SwapchainKHR::from_raw(1)),
        images: Vec::new(),
        acquire_sems: (0..sem_count)
            .map(|i| vk::Semaphore::from_raw((i + 10) as u64))
            .collect(),
        acquire_slot_vals: vec![0; sem_count],
        acquire_slot_pending: vec![false; sem_count],
        image_acquire_seq: vec![None; sem_count],
        present_sems: Vec::new(),
        present_fences: Vec::new(),
        frame_slot: 0,
        width: 128,
        height: 128,
        fullscreen: false,
    }
}

#[test]
fn acquire_sync_orders_graphics_submit_present_and_rollback() {
    let mut st = SwapchainState::new();
    let (idx, generation) = st.table.insert(dummy_entry(3));
    let sc = SwapchainHandle::from_parts(idx, generation);
    let tl = FenceHandle::from_parts(7, 1);

    assert!(!st.has_active_sync());
    assert!(st.take_graphics_sync(tl).is_none());

    let sem0 = vk::Semaphore::from_raw(10);
    st.table
        .get_mut(idx, generation)
        .unwrap()
        .acquire_slot_pending[0] = true;
    st.pending_acquires.push(PendingAcquire {
        swapchain: sc,
        slot: 0,
        image_index: 0,
        sem: sem0,
    });
    assert!(st.has_active_sync());

    let (rb0, bin0, tw0, ts0) = st.take_graphics_sync(tl).expect("expected sync");
    assert_eq!(bin0, vec![(sem0, vk::PipelineStageFlags2::ALL_COMMANDS)]);
    assert_eq!(tw0, None);
    assert_eq!(ts0, Some((tl, 1)));
    assert_eq!(st.table.get(idx, generation).unwrap().acquire_slot_vals[0], 1);
    assert!(!st.table.get(idx, generation).unwrap().acquire_slot_pending[0]);
    assert_eq!(
        st.table.get(idx, generation).unwrap().image_acquire_seq[0],
        Some(1)
    );

    st.restore_graphics_sync(rb0);
    assert_eq!(st.table.get(idx, generation).unwrap().acquire_slot_vals[0], 0);
    assert!(st.table.get(idx, generation).unwrap().acquire_slot_pending[0]);
    assert_eq!(
        st.table.get(idx, generation).unwrap().image_acquire_seq[0],
        None
    );
    assert_eq!(st.pending_acquires.len(), 1);

    let (_, bin1, tw1, ts1) = st.take_graphics_sync(tl).expect("expected retry sync");
    assert_eq!(bin1, vec![(sem0, vk::PipelineStageFlags2::ALL_COMMANDS)]);
    assert_eq!(tw1, None);
    assert_eq!(ts1, Some((tl, 2)));
    assert_eq!(st.table.get(idx, generation).unwrap().acquire_slot_vals[0], 2);

    let (_, bin2, tw2, ts2) = st.take_graphics_sync(tl).expect("second submit waits");
    assert!(bin2.is_empty());
    assert_eq!(tw2, Some((tl, 2)));
    assert_eq!(ts2, None);

    let (prb, img_wait, pend_sig) = st.take_present_sync(sc, 0);
    assert!(prb.is_empty());
    assert_eq!(img_wait, Some(2));
    assert_eq!(pend_sig, None);
    assert!(!st.has_active_sync());

    let sem1 = vk::Semaphore::from_raw(11);
    st.table
        .get_mut(idx, generation)
        .unwrap()
        .acquire_slot_pending[1] = true;
    st.pending_acquires.push(PendingAcquire {
        swapchain: sc,
        slot: 1,
        image_index: 1,
        sem: sem1,
    });
    let (prb2, img_wait2, pend_sig2) = st.take_present_sync(sc, 1);
    assert_eq!(prb2.len(), 1);
    assert_eq!(prb2[0].0.sem, sem1);
    assert_eq!(img_wait2, None);
    assert_eq!(pend_sig2, Some(3));
    assert_eq!(st.table.get(idx, generation).unwrap().acquire_slot_vals[1], 3);
    assert!(!st.has_active_sync());
}

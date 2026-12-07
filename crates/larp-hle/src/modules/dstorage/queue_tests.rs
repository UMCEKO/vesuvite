use super::*;

/// The queue's table has spare slots past the 2020 ones, each its own
/// logging stub, so a newer method never jumps past the table.
#[test]
fn the_queue_table_has_room_after_its_last_method() {
    let table = &QUEUE_VTABLE.0;
    assert!(table.len() >= 16, "{} slots", table.len());
    let spares = &table[12..];
    assert!(spares.iter().all(|f| !f.is_null()));
    for (i, f) in spares.iter().enumerate() {
        assert!(!spares[..i].contains(f), "spare slot {} repeats", 12 + i);
    }
}

#[test]
fn the_staging_gate_charges_plain_files_and_the_overlapping_decode_buffers() {
    let base = Request {
        options: 0, destination: std::ptr::null_mut(), _page_offset: 0, destination_size: 64 << 20,
        source: std::ptr::null(), offset: 0, source_size: 8 << 20, intermediate_size: 24 << 20,
        tag: 0, name: std::ptr::null(),
    };
    let size = |options| staging_bytes(&Request { options, ..base });
    assert_eq!(size(0) * 4, STAGING);
    assert_eq!(size(MEMORY_SOURCE), 0);
    assert_eq!(size(ZLIB), 8 << 20);
    assert_eq!(size(ZLIB | 2), STAGING);
    assert_eq!(size(MEMORY_SOURCE | ZLIB | 2), 24 << 20);
}

fn queue_for_test() -> *mut Instance<Queue> {
    let desc = QueueDesc { source_type: 0, capacity: 8, priority: 0, name: std::ptr::null(), unknown: 1 };
    let mut raw = std::ptr::null_mut();
    assert_eq!(create_queue(std::ptr::null(), &desc, std::ptr::null(), &mut raw), S_OK);
    raw.cast()
}

#[test]
fn cancelling_a_queue_leaves_an_overlapping_running_read_protected() {
    let (a, b) = (queue_for_test(), queue_for_test());
    let mut bytes = [0u8; 96];
    let source = [1u8; 32];
    let at = bytes.as_ptr() as usize;
    let r = Request {
        options: MEMORY_SOURCE, destination: bytes.as_mut_ptr().cast(), _page_offset: 0, destination_size: 32,
        source: source.as_ptr().cast(), offset: 0, source_size: 32, intermediate_size: 0, tag: 0, name: std::ptr::null(),
    };
    enqueue_request(a, &r);
    enqueue_request(b, &r);
    enqueue_request(b, &Request { destination: bytes[64..].as_mut_ptr().cast(), ..r });
    assert!(destination_in_flight(at + 64, 32));

    let scheduler = scheduler().unwrap();
    let job = {
        let mut lanes = scheduler.lock();
        // SAFETY: the test holds its newly created queue until `release`.
        let id = unsafe { (*a).state.id };
        lanes.submit(id);
        assert!(lanes.destinations.meets(at, 32));
        let job = lanes.start().expect("the submitted read");
        assert_eq!(job.lane, id);
        job
    };
    close(b);
    assert!(!destination_in_flight(at + 64, 32));
    assert!(destination_in_flight(at + 31, 1));
    scheduler.lock().finish(&job, Err(E_INVALIDARG));
    assert!(!destination_in_flight(at, 32));
    release(a);
    release(b);
}

#[test]
fn dstorage_workers_are_capped_by_installed_memory() {
    assert_eq!(dstorage_workers_for(Some(15), 16), 4);
    assert_eq!(dstorage_workers_for(Some(16), 16), 4);
    assert_eq!(dstorage_workers_for(Some(17), 16), 6);
    assert_eq!(dstorage_workers_for(Some(23), 16), 6);
    assert_eq!(dstorage_workers_for(Some(24), 16), 6);
    assert_eq!(dstorage_workers_for(Some(25), 16), 12);
    assert_eq!(dstorage_workers_for(Some(31), 24), 12);
    assert_eq!(dstorage_workers_for(Some(32), 16), 12);
    assert_eq!(dstorage_workers_for(Some(33), 32), 16);
    assert_eq!(dstorage_workers_for(Some(63), 32), 16);
    assert_eq!(dstorage_workers_for(Some(64), 32), 16);
    assert_eq!(dstorage_workers_for(Some(65), 32), 24);
    assert_eq!(dstorage_workers_for(Some(128), 32), 24);
    assert_eq!(dstorage_workers_for(None, 12), 8);
    assert_eq!(dstorage_workers_for(Some(32), 4), 4);
    assert_eq!(dstorage_workers_for(Some(16), 0), 1);
}

fn test_lanes(staging: u64) -> Lanes {
    Lanes {
        lanes: HashMap::new(),
        destinations: Default::default(),
        next_id: 0,
        next_seq: 0,
        staged: 0,
        staging,
        starved: false,
        blocked: None,
        clock: [0; 3],
        now: 0,
        lane_now: [0; 3],
    }
}

fn test_req(source_size: u32, options: u64) -> Request {
    Request {
        options,
        destination: std::ptr::null_mut(),
        _page_offset: 0,
        destination_size: source_size,
        source: std::ptr::null(),
        offset: 0,
        source_size,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    }
}

fn push_read(lanes: &mut Lanes, id: u64, source_size: u32) {
    lanes
        .lanes
        .get_mut(&id)
        .unwrap()
        .unsubmitted
        .push(Command::Read(test_req(source_size, 0), None));
    lanes.submit(id);
}

#[test]
fn start_bypasses_head_of_line_blocking_across_lanes_and_allows_first_large_request() {
    let mut lanes = test_lanes(16 << 20);
    lanes.lanes.insert(1, Lane::new(1, 8));
    lanes.lanes.insert(2, Lane::new(0, 8));

    // First large request (> staging) is still allowed when staged == 0.
    push_read(&mut lanes, 1, 20 << 20);
    let mut large = lanes.start().expect("first large request allowed");
    assert_eq!(large.lane, 1);
    assert_eq!(lanes.staged, 20 << 20);
    lanes.release_staging(&mut large);
    assert_eq!(lanes.staged, 0);
    assert_eq!(large.staging, 0);
    lanes.finish(&large, Ok(()));
    assert_eq!(lanes.staged, 0);

    // Hold 10 MiB in flight; high-priority lane 1 wants 12 MiB (doesn't fit),
    // normal-priority lane 2 wants 4 MiB (fits) -> lane 2 starts instead of HoL blocking.
    push_read(&mut lanes, 2, 10 << 20);
    let hold = lanes.start().expect("10 MiB request fits");
    assert_eq!(lanes.staged, 10 << 20);

    push_read(&mut lanes, 1, 12 << 20);
    push_read(&mut lanes, 2, 4 << 20);

    let small = lanes.start().expect("smaller lane 2 request bypasses HoL");
    assert_eq!(small.lane, 2);
    assert_eq!(lanes.staged, 14 << 20);
    assert!(!lanes.starved);

    // Now only lane 1's 12 MiB remains and doesn't fit -> starved.
    assert!(lanes.start().is_none());
    assert!(lanes.starved);

    lanes.finish(&hold, Ok(()));
    lanes.finish(&small, Ok(()));
    assert_eq!(lanes.staged, 0);
    let now_fits = lanes.start().expect("lane 1 fits once staging freed");
    assert_eq!(now_fits.lane, 1);
    lanes.finish(&now_fits, Ok(()));
}

#[test]
fn start_prevents_hol_starvation_under_sustained_small_requests() {
    // 1. Sustained stream of small requests while a holding job keeps staging > 0.
    let mut lanes = test_lanes(16 << 20);
    lanes.lanes.insert(1, Lane::new(1, 32));
    lanes.lanes.insert(2, Lane::new(0, 64));

    push_read(&mut lanes, 2, 10 << 20);
    let hold = lanes.start().expect("10 MiB hold starts");
    assert_eq!(lanes.staged, 10 << 20);

    push_read(&mut lanes, 1, 12 << 20);
    for _ in 0..8 {
        push_read(&mut lanes, 2, 2 << 20);
    }

    let mut bypasses = 0usize;
    for _ in 0..(MAX_HOL_BYPASS + 4) {
        if let Some(job) = lanes.start() {
            assert_eq!(job.lane, 2, "only small fitting requests may bypass hold");
            bypasses += 1;
            lanes.finish(&job, Ok(()));
            push_read(&mut lanes, 2, 2 << 20);
        } else {
            assert!(lanes.starved);
            break;
        }
    }
    assert_eq!(bypasses, MAX_HOL_BYPASS);

    lanes.finish(&hold, Ok(()));
    assert_eq!(lanes.staged, 0);
    let large = lanes
        .start()
        .expect("blocked large winner starts immediately after drain");
    assert_eq!(large.lane, 1);
    assert_eq!(large.staging, 12 << 20);
    lanes.finish(&large, Ok(()));

    // 2. Partial drain where hold finishes while a 6 MiB bypass stays in flight:
    //    subsequent 6 MiB requests cannot keep staged >= 6 MiB forever.
    let mut lanes = test_lanes(16 << 20);
    lanes.lanes.insert(1, Lane::new(1, 32));
    lanes.lanes.insert(2, Lane::new(0, 64));

    push_read(&mut lanes, 2, 8 << 20);
    let hold = lanes.start().expect("8 MiB hold starts");
    push_read(&mut lanes, 1, 12 << 20);
    push_read(&mut lanes, 2, 6 << 20);
    push_read(&mut lanes, 2, 6 << 20);

    let mut in_flight = lanes.start().expect("first 6 MiB bypasses hold");
    assert_eq!(in_flight.lane, 2);
    lanes.finish(&hold, Ok(()));
    assert_eq!(lanes.staged, 6 << 20);

    let mut total_bypasses = 1usize;
    for _ in 0..MAX_HOL_BYPASS {
        push_read(&mut lanes, 2, 6 << 20);
        if let Some(next) = lanes.start() {
            assert_eq!(next.lane, 2);
            total_bypasses += 1;
            lanes.finish(&in_flight, Ok(()));
            in_flight = next;
        } else {
            assert!(lanes.starved);
            break;
        }
    }
    assert_eq!(total_bypasses, MAX_HOL_BYPASS);
    assert!(lanes.start().is_none());
    assert!(lanes.starved);

    lanes.finish(&in_flight, Ok(()));
    assert_eq!(lanes.staged, 0);
    let large = lanes
        .start()
        .expect("12 MiB winner starts once remaining bypass drains");
    assert_eq!(large.lane, 1);
    lanes.finish(&large, Ok(()));

    // 3. Oversized winner (> staging) still starts at staged == 0 even with small stream.
    let mut lanes = test_lanes(16 << 20);
    lanes.lanes.insert(1, Lane::new(1, 32));
    lanes.lanes.insert(2, Lane::new(0, 64));

    push_read(&mut lanes, 2, 10 << 20);
    let hold = lanes.start().expect("10 MiB hold starts");
    push_read(&mut lanes, 1, 20 << 20);
    for _ in 0..8 {
        push_read(&mut lanes, 2, 2 << 20);
    }

    for _ in 0..MAX_HOL_BYPASS {
        let job = lanes.start().expect("bypass within budget");
        assert_eq!(job.lane, 2);
        lanes.finish(&job, Ok(()));
        push_read(&mut lanes, 2, 2 << 20);
    }
    assert!(lanes.start().is_none());
    assert!(lanes.starved);

    lanes.finish(&hold, Ok(()));
    assert_eq!(lanes.staged, 0);
    let oversized = lanes
        .start()
        .expect("oversized request starts when staged == 0");
    assert_eq!(oversized.lane, 1);
    assert_eq!(lanes.staged, 20 << 20);
    lanes.finish(&oversized, Ok(()));

    let resumed = lanes
        .start()
        .expect("small stream resumes once oversized finishes");
    assert_eq!(resumed.lane, 2);
    lanes.finish(&resumed, Ok(()));
}

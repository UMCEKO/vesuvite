use super::*;

/// A complete walk's total.
fn walk(reservations: &mut BTreeMap<usize, usize>) -> usize {
    committed_private(reservations).expect("a complete walk")
}

/// A query that fails partway gives no total, and the reservation is
/// kept to be walked again; one that answers every region gives one.
#[test]
fn title_memory_walk_with_a_failed_query_gives_no_total() {
    const BASE: usize = 0x10_0000_0000;
    let region = |at: usize, size: usize| RegionInfo {
        base_address: at,
        allocation_base: BASE,
        region_size: size,
        state: MEM_COMMIT,
        mem_type: MEM_PRIVATE,
    };
    let mut reservations = BTreeMap::from([(BASE, 4 * MIB)]);
    // The first 1 MiB answered, then nothing.
    let mut asked = 0;
    let total = committed_private_with(&mut reservations, |at| {
        asked += 1;
        (at == BASE).then(|| region(at, MIB))
    });
    assert_eq!(total, None, "a partial total is not given");
    assert_eq!(asked, 2);
    assert!(reservations.contains_key(&BASE), "kept, to be walked again");
    // A region of no size is no answer either.
    let total = committed_private_with(&mut reservations, |at| Some(region(at, if at == BASE { MIB } else { 0 })));
    assert_eq!(total, None);
    // Every region answered: the whole.
    let total = committed_private_with(&mut reservations, |at| Some(region(at, MIB)));
    assert_eq!(total, Some(4 * MIB));
}

/// A reservation counts what is committed of it.
#[test]
fn title_memory_counts_committed_pages_of_its_reservations() {
    const SIZE: usize = 4 * MIB;
    // SAFETY: a fresh reservation of our own.
    let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    assert_ne!(base, 0);
    let mut reservations = BTreeMap::from([(base, SIZE)]);
    assert_eq!(walk(&mut reservations), 0, "reserved only");
    // Two separate committed ranges: 64 KiB at the start, 1 MiB at 2 MiB.
    for (at, len) in [(base, 64 << 10), (base + 2 * MIB, MIB)] {
        // SAFETY: inside the reservation.
        assert!(!unsafe { crate::os::mem::virtual_alloc(at as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null());
    }
    assert_eq!(walk(&mut reservations), (64 << 10) + MIB);
    assert_eq!(reservations.len(), 1);
    // SAFETY: our reservation, released whole.
    assert!(unsafe { crate::os::mem::virtual_free(base as *mut c_void, 0, MEM_RELEASE) });
}

/// A reservation whose base was reused by a smaller allocation, with
/// another allocation right after it, is forgotten: the walk never
/// counts memory of another allocation. (Told by a fake query, so no
/// test depends on the system giving an address back.)
#[test]
fn title_memory_forgets_a_reservation_whose_base_is_reused_smaller() {
    const BASE: usize = 0x11_0000_0000;
    const SIZE: usize = 4 * MIB;
    const SMALL: usize = 64 << 10;
    let mut reservations = BTreeMap::from([(BASE, SIZE)]);
    // At the base, a committed 64 KiB allocation of its own base; after
    // it, another allocation's.
    let total = committed_private_with(&mut reservations, |at| {
        Some(RegionInfo {
            base_address: at,
            allocation_base: if at < BASE + SMALL { BASE } else { BASE + SMALL },
            region_size: SMALL,
            state: MEM_COMMIT,
            mem_type: MEM_PRIVATE,
        })
    });
    assert_eq!(total, Some(0), "nothing of another allocation is counted");
    assert!(reservations.is_empty(), "the stale reservation is forgotten");
}

/// A reservation the title releases is counted until then and forgotten
/// at the release, so a later allocation of exactly the same base and
/// size (which the walk alone could not tell apart) is never counted.
#[test]
fn title_memory_forgets_a_reservation_at_its_release() {
    const SIZE: usize = 4 * MIB;
    // SAFETY: a fresh reservation of our own, committed in full.
    let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert_ne!(base, 0);
    record_reservation(base, SIZE);
    assert_eq!(walk(&mut BTreeMap::from([(base, SIZE)])), SIZE, "counted before the release");
    assert_ne!(title_virtual_free(base as *mut c_void, 0, MEM_RELEASE), 0);
    assert!(!reservations().contains_key(&base), "forgotten at the release");
}

/// A release forgets only the entry it found: one recorded at the same
/// base by another thread between the release and the forgetting stays.
/// A failed release forgets nothing.
#[test]
fn a_release_forgets_only_the_reservation_it_released() {
    const SIZE: usize = 4 * MIB;
    // Addresses no test allocates; `free` stands in for the host.
    let (raced, plain, failed) = (0x7d_0000_0000, 0x7d_1000_0000, 0x7d_2000_0000);
    record_reservation(raced, SIZE);
    let first = reservations()[&raced];
    assert!(release_reservation(raced, || {
        record_reservation(raced, SIZE);
        true
    }));
    let after = reservations().get(&raced).copied();
    assert!(after.is_some_and(|r| r != first), "the new reservation stays: {after:?}");
    record_reservation(plain, SIZE);
    assert!(release_reservation(plain, || true));
    assert!(!reservations().contains_key(&plain));
    record_reservation(failed, SIZE);
    assert!(!release_reservation(failed, || false));
    assert!(reservations().contains_key(&failed), "not released, not forgotten");
    reservations().retain(|&at, _| at != raced && at != failed);
}

/// `XMemVirtualAlloc` records a reservation of its own but not a
/// placeholder for 64 KiB pages, and the 32-bit default allocator's
/// block is a reservation forgotten at `XMemFreeDefault`.
#[test]
fn xmem_records_its_reservations_but_not_placeholders() {
    const SIZE: usize = 4 * MIB;
    let at = XMemVirtualAlloc(std::ptr::null_mut(), SIZE, MEM_RESERVE | MEM_COMMIT, 0, PAGE_READWRITE) as usize;
    assert_ne!(at, 0);
    assert_eq!(reservations().get(&at).map(|r| r.size), Some(SIZE));
    assert_ne!(title_virtual_free(at as *mut c_void, 0, MEM_RELEASE), 0);
    assert!(!reservations().contains_key(&at));
    assert!(records(MEM_RESERVE) && records(MEM_RESERVE | MEM_COMMIT));
    assert!(!records(MEM_COMMIT) && !records(MEM_RESERVE | MEM_RESERVE_PLACEHOLDER));
    let placeholder = XMemVirtualAlloc(std::ptr::null_mut(), SIZE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
    assert_ne!(placeholder, 0);
    assert!(!reservations().contains_key(&placeholder), "a placeholder is not recorded");
    let block = XMemAllocDefault(SIZE, ALLOC_32BIT);
    assert!(!block.is_null());
    assert!(reservations().contains_key(&(block as usize)), "a 32-bit block is a reservation");
    XMemFreeDefault(block, ALLOC_32BIT);
    assert!(!reservations().contains_key(&(block as usize)), "forgotten at its free");
}

/// `LARP_TITLE_MEMORY` and what the title is told.
#[test]
fn the_title_is_told_its_own_memory_only_when_asked_and_known() {
    assert_eq!(title_mode(None), Some(false));
    assert_eq!(title_mode(Some("process")), Some(false));
    assert_eq!(title_mode(Some(" Title ")), Some(true));
    for unknown in ["1", "on", "titel"] {
        assert_eq!(title_mode(Some(unknown)), None, "{unknown}");
    }
    assert_eq!(told(Some(5), 9, true), 5);
    assert_eq!(told(Some(5), 9, false), 9);
    assert_eq!(told(None, 9, true), 9, "no figure yet: the process'");
}

/// The release hook serves the title's `VirtualFree` from kernel32,
/// kernelbase and the memory API set, and is listed only when asked.
#[test]
fn the_release_hook_is_listed_only_with_title_memory() {
    let hook = release_module();
    assert_eq!(hook.dlls, ["kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"]);
    assert_eq!(hook.exports[0].address, title_virtual_free as *const () as usize);
    let listed = |title| super::super::all_with(title).iter().any(|m| m.name == hook.name);
    assert!(listed(true) && !listed(false));
}

/// The walk of a copy forgets a reservation found released, but not a
/// new one recorded at the same base meanwhile (another number).
#[test]
fn title_memory_walk_forgets_released_but_keeps_one_recorded_since() {
    const SIZE: usize = 4 * MIB;
    // An address no test allocates; the walk is told it is free.
    let base = 0x7e_0000_0000;
    record_reservation(base, SIZE);
    let first = reservations()[&base];
    // The walk's copy, and its finding: released.
    let recorded = [(base, first)];
    let mut walked = BTreeMap::from([(base, SIZE)]);
    let free = |at: usize| {
        Some(RegionInfo {
            base_address: at,
            region_size: SIZE,
            state: MEM_FREE,
            ..Default::default()
        })
    };
    assert_eq!(committed_private_with(&mut walked, free), Some(0));
    assert!(walked.is_empty(), "found released");
    // Meanwhile the title made it again.
    record_reservation(base, SIZE);
    let second = reservations()[&base];
    assert_ne!(first, second);
    forget_walked_out(&recorded, &walked);
    assert_eq!(reservations().get(&base), Some(&second), "the newer one stays");
    // Without one made since, the released one is forgotten.
    forget_walked_out(&[(base, second)], &walked);
    assert!(!reservations().contains_key(&base));
}

/// Physical pages count from their allocation to their release, a page
/// at a time, and a page released twice counts once.
#[test]
fn title_memory_counts_physical_pages_while_they_are_held() {
    let _guard = PHYSICAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = PHYSICAL_BYTES.load(Ordering::Relaxed);
    let mut count = 3usize;
    let mut pages = [0usize; 3];
    assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
    assert_eq!(count, 3);
    assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before + 3 * PAGE);
    assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before + PAGE);
    // The first again (already released) and the last: only the last counts.
    let again = [pages[0], pages[2]];
    assert_eq!(XMemFreePhysicalPages(2, again.as_ptr()), 1);
    assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before);
    // A failed allocation counts nothing.
    let mut none = 0usize;
    assert_eq!(XMemAllocatePhysicalPages(0, &mut none, pages.as_mut_ptr()), 0);
    assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before);
}

/// `XMemAllocDefault` blocks count while they live.
#[test]
fn title_memory_counts_default_allocator_blocks() {
    let before = HEAP_BYTES.load(Ordering::Relaxed);
    let block = XMemAllocDefault(1000, 0);
    assert!(!block.is_null());
    assert!(HEAP_BYTES.load(Ordering::Relaxed) >= before + 1000);
    XMemFreeDefault(block, 0);
    assert_eq!(HEAP_BYTES.load(Ordering::Relaxed), before);
}

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use super::pagemap::*;
use super::pagemap_sys::*;
use super::*;

pub(super) static WATCH_TEST_LOCK: Mutex<()> = Mutex::new(());
static ISOLATED_VA_SLOT: AtomicUsize = AtomicUsize::new(0);

fn ensure_fallback_signals() {
    if !is_active() {
        larp_loader::linux::signal::install_signal_handlers();
    }
}

struct MmapGuard {
    ptr: *mut libc::c_void,
    len: usize,
}

impl Drop for MmapGuard {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr, self.len);
        }
    }
}

struct RemapCleanup {
    addr: usize,
    len: usize,
}

impl Drop for RemapCleanup {
    fn drop(&mut self) {
        title_memory_remapped(self.addr, self.len);
    }
}

struct FdGuard(libc::c_int);

impl Drop for FdGuard {
    fn drop(&mut self) {
        if self.0 >= 0 {
            unsafe {
                libc::close(self.0);
            }
        }
    }
}

fn alloc_anon_aligned(blocks: usize, prot: libc::c_int) -> (MmapGuard, usize) {
    alloc_isolated_anon(blocks, prot)
}

fn alloc_isolated_anon(blocks: usize, prot: libc::c_int) -> (MmapGuard, usize) {
    let len = blocks * BLOCK;
    for _ in 0..64 {
        let slot = ISOLATED_VA_SLOT.fetch_add(1, AtomicOrdering::Relaxed);
        let hint = 0x2000_0000_0000usize + slot * 0x1000_0000usize;
        let ptr = unsafe {
            libc::mmap(
                hint as *mut libc::c_void,
                len,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if ptr != libc::MAP_FAILED && ptr as usize == hint {
            return (MmapGuard { ptr, len }, hint);
        }
        if ptr != libc::MAP_FAILED {
            unsafe {
                libc::munmap(ptr, len);
            }
        }
    }
    let total = (blocks + 1) * BLOCK;
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            total,
            prot,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(ptr, libc::MAP_FAILED);
    let aligned = ((ptr as usize) + BLOCK - 1) & !(BLOCK - 1);
    (MmapGuard { ptr, len: total }, aligned)
}

fn alloc_memfd_pair(blocks: usize) -> (FdGuard, MmapGuard, MmapGuard, usize, usize) {
    let size = blocks * BLOCK;
    let fd = unsafe { libc::memfd_create(c"larp-watch-test".as_ptr(), libc::MFD_CLOEXEC) };
    assert!(fd >= 0);
    assert_eq!(unsafe { libc::ftruncate(fd, size as libc::off_t) }, 0);
    let fd = FdGuard(fd);
    let (map_a, addr_a) = map_memfd_aligned(fd.0, blocks);
    let (map_b, addr_b) = map_memfd_aligned(fd.0, blocks);
    (fd, map_a, map_b, addr_a, addr_b)
}

fn map_memfd_aligned(fd: libc::c_int, blocks: usize) -> (MmapGuard, usize) {
    let size = blocks * BLOCK;
    let (guard, aligned) = alloc_isolated_anon(blocks, libc::PROT_NONE);
    let mapped = unsafe {
        libc::mmap(
            aligned as *mut libc::c_void,
            size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_FIXED,
            fd,
            0,
        )
    };
    assert_eq!(mapped as usize, aligned);
    (guard, aligned)
}

fn stamp_of(written: &[(usize, u64)], block: usize) -> Option<u64> {
    written.iter().find(|&&(b, _)| b == block).map(|&(_, t)| t)
}

#[test]
fn pagemap_env_parsing_handles_defaults_and_opt_outs() {
    assert!(pagemap_env_enabled(None));
    assert!(pagemap_env_enabled(Some("")));
    assert!(pagemap_env_enabled(Some("1")));
    assert!(pagemap_env_enabled(Some("true")));
    assert!(pagemap_env_enabled(Some("on")));
    assert!(pagemap_env_enabled(Some("yes")));
    for v in ["0", " 0 ", "false", "FALSE", "no", "NO", "off", "Off\n"] {
        assert!(!pagemap_env_enabled(Some(v)), "{v:?} should disable pagemap");
    }
}

#[test]
fn interval_run_helpers_match_reference_set() {
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..300 {
        let mut ref_set = [false; 128];
        let mut runs = Vec::new();
        for _ in 0..24 {
            let a = (next() % 128) as usize;
            let b = (a + 1 + (next() % 20) as usize).min(128);
            if next() % 3 != 0 {
                runs_insert(&mut runs, a, b);
                for slot in &mut ref_set[a..b] {
                    *slot = true;
                }
            } else {
                let removed = runs_remove(&mut runs, a, b);
                let mut exp_rem = Vec::new();
                for (i, slot) in ref_set[a..b].iter_mut().enumerate() {
                    if *slot {
                        exp_rem.push(a + i);
                        *slot = false;
                    }
                }
                let mut got_rem = Vec::new();
                for &(r0, r1) in &removed {
                    got_rem.extend(r0..r1);
                }
                assert_eq!(got_rem, exp_rem);
            }
            for w in runs.windows(2) {
                assert!(w[0].0 < w[0].1 && w[0].1 < w[1].0);
            }
            let qa = (next() % 128) as usize;
            let qb = (qa + (next() % 24) as usize).min(128);
            assert_eq!(runs_covers(&runs, qa, qb), ref_set[qa..qb].iter().all(|&x| x));
            let mut got_miss = Vec::new();
            for (m0, m1) in runs_missing(&runs, qa, qb) {
                got_miss.extend(m0..m1);
            }
            let exp_miss: Vec<usize> = (qa..qb).filter(|&i| !ref_set[i]).collect();
            assert_eq!(got_miss, exp_miss);
            let mut got_hit = Vec::new();
            for (h0, h1) in runs_intersect(&runs, qa, qb) {
                got_hit.extend(h0..h1);
            }
            let exp_hit: Vec<usize> = (qa..qb).filter(|&i| ref_set[i]).collect();
            assert_eq!(got_hit, exp_hit);
        }
    }
    let mut blocks = vec![9, 4, 5, 4, 1, 6, 2];
    assert_eq!(merge_blocks_to_runs(&mut blocks), vec![(1, 3), (4, 7), (9, 10)]);
}

#[test]
fn pagemap_anon_tracks_4k_writes_at_64k_granularity_without_mprotect() {
    let _serial = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ensure_fallback_signals();
    let (_map, base) = alloc_anon_aligned(4, libc::PROT_READ | libc::PROT_WRITE);
    let _clean = RemapCleanup { addr: base, len: 4 * BLOCK };
    let b0 = base / BLOCK;

    let (ask1, w1) = writes(base, base + 4 * BLOCK).expect("writes should succeed");
    assert!(ask1 >= 1);
    for i in 0..4 {
        assert!(stamp_of(&w1, b0 + i).is_some());
    }
    if is_active() {
        assert!(writable(base));
        assert!(backend().unwrap().is_block_registered(b0));
    } else {
        assert!(!writable(base));
    }

    let (ask2, w2) = writes(base, base + 4 * BLOCK).expect("second writes should succeed");
    assert!(ask2 >= ask1);
    assert_eq!(w2, w1);

    let mut sum = 0u8;
    for i in 0..4 {
        sum = sum.wrapping_add(unsafe { std::ptr::read_volatile((base + i * BLOCK + 4096) as *const u8) });
    }
    let _ = sum;
    let (_, w_read) = writes(base, base + 4 * BLOCK).expect("read-only access must stay clean");
    assert_eq!(w_read, w1);

    unsafe {
        std::ptr::write_volatile((base + BLOCK + 7 * 4096) as *mut u8, 0x33);
        std::ptr::write_volatile((base + 4 * BLOCK - 1) as *mut u8, 0x77);
    }
    let (ask3, w3) = writes(base, base + 4 * BLOCK).expect("writes after mutation");
    assert_eq!(stamp_of(&w3, b0), stamp_of(&w1, b0));
    assert!(stamp_of(&w3, b0 + 1).unwrap() > stamp_of(&w1, b0 + 1).unwrap());
    assert_eq!(stamp_of(&w3, b0 + 2), stamp_of(&w1, b0 + 2));
    assert!(stamp_of(&w3, b0 + 3).unwrap() > stamp_of(&w1, b0 + 3).unwrap());
    assert!(ask3 >= stamp_of(&w3, b0 + 3).unwrap());

    let (_, w4) = writes(base, base + 4 * BLOCK).expect("writes must re-arm cleanly");
    if is_active() {
        assert_eq!(w4, w3);
    } else {
        assert_eq!(stamp_of(&w4, b0), stamp_of(&w3, b0));
        assert_eq!(stamp_of(&w4, b0 + 2), stamp_of(&w3, b0 + 2));
    }
}

#[test]
fn pagemap_memfd_watched_and_unlinked_dual_map_match_mprotect_parity() {
    let _serial = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ensure_fallback_signals();
    let (_fd, _map_a, _map_b, addr_a, addr_b) = alloc_memfd_pair(2);
    let _clean_a = RemapCleanup { addr: addr_a, len: 2 * BLOCK };
    let _clean_b = RemapCleanup { addr: addr_b, len: 2 * BLOCK };
    let ba = addr_a / BLOCK;

    if let Some(pm) = backend() {
        assert!(pm.has_shmem());
    }
    unsafe {
        std::ptr::write_volatile(addr_b as *mut u8, 0x11);
    }

    let (_, w1) = writes(addr_a, addr_a + 2 * BLOCK).expect("initial memfd writes");
    assert!(stamp_of(&w1, ba).is_some());
    assert!(stamp_of(&w1, ba + 1).is_some());
    assert_eq!(unsafe { std::ptr::read_volatile(addr_a as *const u8) }, 0x11);
    if is_active() {
        assert!(writable(addr_a));
    } else {
        assert!(!writable(addr_a));
    }

    let (_, w2) = writes(addr_a, addr_a + 2 * BLOCK).expect("clean memfd scan");
    assert_eq!(w2, w1);

    unsafe {
        std::ptr::write_volatile((addr_a + BLOCK + 123) as *mut u8, 0xAB);
    }
    assert_eq!(unsafe { std::ptr::read_volatile((addr_b + BLOCK + 123) as *const u8) }, 0xAB);
    let (_, w3) = writes(addr_a, addr_a + 2 * BLOCK).expect("write via watched memfd mapping");
    assert_eq!(stamp_of(&w3, ba), stamp_of(&w1, ba));
    assert!(stamp_of(&w3, ba + 1).unwrap() > stamp_of(&w1, ba + 1).unwrap());

    let (_, w4) = writes(addr_a, addr_a + 2 * BLOCK).expect("memfd re-armed cleanly");
    if is_active() {
        assert_eq!(w4, w3);
    } else {
        assert_eq!(stamp_of(&w4, ba), stamp_of(&w3, ba));
    }

    // Writing through an unlinked MAP_SHARED alias touches only B's PTEs, matching mprotect parity on Linux.
    unsafe {
        std::ptr::write_volatile((addr_b + 55) as *mut u8, 0xCD);
    }
    assert_eq!(unsafe { std::ptr::read_volatile((addr_a + 55) as *const u8) }, 0xCD);
    let (_, w5) = writes(addr_a, addr_a + 2 * BLOCK).expect("unlinked alias write does not dirty A PTEs");
    assert_eq!(stamp_of(&w5, ba), stamp_of(&w4, ba));

    our_write(addr_a, BLOCK, || unsafe {
        std::ptr::write_volatile((addr_a + 55) as *mut u8, 0xEF);
    });
    let (_, w6) = writes(addr_a, addr_a + 2 * BLOCK).expect("our_write on A is observed");
    assert!(stamp_of(&w6, ba).unwrap() > stamp_of(&w5, ba).unwrap());

    title_memory_remapped(addr_a, 2 * BLOCK);
    let (_, w7) = writes(addr_a, addr_a + 2 * BLOCK).expect("remap forces fresh dirty report");
    assert!(stamp_of(&w7, ba).unwrap() > stamp_of(&w6, ba).unwrap());
    assert!(stamp_of(&w7, ba + 1).unwrap() > stamp_of(&w6, ba + 1).unwrap());
}

#[test]
fn pagemap_memfd_dual_map_with_titleviews_catches_alias_writes() {
    let _serial = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ensure_fallback_signals();
    let (fd, _map_a, _map_b, addr_a, addr_b) = alloc_memfd_pair(2);
    let _clean_a = RemapCleanup { addr: addr_a, len: 2 * BLOCK };
    let _clean_b = RemapCleanup { addr: addr_b, len: 2 * BLOCK };
    let sec_id = (fd.0 as usize) + 0x1000_0000;
    let ba = addr_a / BLOCK;
    let bb = addr_b / BLOCK;

    crate::titleviews::title_memory_view(addr_a, 2 * BLOCK, sec_id, 0);
    crate::titleviews::title_memory_view(addr_b, 2 * BLOCK, sec_id, 0);

    let (_, w1) = writes(addr_a, addr_a + 2 * BLOCK).expect("initial aliased writes");
    assert!(stamp_of(&w1, ba).is_some() && stamp_of(&w1, ba + 1).is_some());
    let (_, w2) = writes(addr_a, addr_a + 2 * BLOCK).expect("clean after arm");
    assert_eq!(w2, w1);

    unsafe {
        std::ptr::write_volatile((addr_b + BLOCK + 4096) as *mut u8, 0x99);
    }
    let (_, w3) = writes(addr_a, addr_a + 2 * BLOCK).expect("write through registered alias B caught by A");
    assert_eq!(stamp_of(&w3, ba), stamp_of(&w1, ba));
    assert!(stamp_of(&w3, ba + 1).unwrap() > stamp_of(&w1, ba + 1).unwrap());

    let (_, w4) = writes(addr_a, addr_a + 2 * BLOCK).expect("clean after alias re-arm");
    if is_active() {
        assert_eq!(w4, w3);
    }

    let (_map_c, addr_c) = map_memfd_aligned(fd.0, 2);
    let _clean_c = RemapCleanup { addr: addr_c, len: 2 * BLOCK };
    crate::titleviews::title_memory_view(addr_c, 2 * BLOCK, sec_id, 0);
    unsafe {
        std::ptr::write_volatile((addr_c + 16) as *mut u8, 0x42);
    }
    let (_, w5) = writes(addr_a, addr_a + 2 * BLOCK).expect("late alias view_mapped marks A dirty and arms C");
    assert!(stamp_of(&w5, ba).unwrap() > stamp_of(&w4, ba).unwrap());

    let (_, w6) = writes(addr_a, addr_a + 2 * BLOCK).expect("clean after C armed");
    if is_active() {
        assert_eq!(w6, w5);
    }
    unsafe {
        std::ptr::write_volatile((addr_c + BLOCK + 16) as *mut u8, 0x43);
    }
    let (_, w7) = writes(addr_a, addr_a + 2 * BLOCK).expect("subsequent write via late alias C caught by A");
    assert!(stamp_of(&w7, ba + 1).unwrap() > stamp_of(&w6, ba + 1).unwrap());

    let (_, wb1) = writes(addr_b, addr_b + 2 * BLOCK).expect("promoting alias B to direct watch reports dirty");
    assert!(stamp_of(&wb1, bb).is_some() && stamp_of(&wb1, bb + 1).is_some());
    let (_, wb2) = writes(addr_b, addr_b + 2 * BLOCK).expect("B clean after promote");
    if is_active() {
        assert_eq!(wb2, wb1);
    }

    unsafe {
        std::ptr::write_volatile((addr_a + 64) as *mut u8, 0x7E);
    }
    let (_, wa8) = writes(addr_a, addr_a + 2 * BLOCK).expect("write to A consumed by A");
    assert!(stamp_of(&wa8, ba).unwrap() > stamp_of(&w7, ba).unwrap());
    let (_, wb3) = writes(addr_b, addr_b + 2 * BLOCK).expect("A write propagates to directly watched alias B");
    assert!(stamp_of(&wb3, bb).unwrap() > stamp_of(&wb2, bb).unwrap());
}

#[test]
fn pagemap_prot_none_holes_and_unnotified_remap_recovery() {
    let _serial = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ensure_fallback_signals();
    let (_map, base) = alloc_isolated_anon(3, libc::PROT_NONE);
    let _clean = RemapCleanup { addr: base, len: 3 * BLOCK };
    let b0 = base / BLOCK;

    let (_, w1) = writes(base, base + 3 * BLOCK).expect("PROT_NONE writes should succeed");
    if is_active() {
        assert!(!accessible(base, false));
    }
    let (_, w2) = writes(base, base + 3 * BLOCK).expect("PROT_NONE stays clean");
    assert_eq!(w2, w1);

    assert_eq!(
        unsafe { libc::mprotect((base + BLOCK) as *mut libc::c_void, BLOCK, libc::PROT_READ | libc::PROT_WRITE) },
        0
    );
    unsafe {
        std::ptr::write_volatile((base + BLOCK) as *mut u8, 0x55);
    }
    let (_, w3) = writes(base, base + 3 * BLOCK).expect("committed middle write caught");
    if is_active() {
        assert!(stamp_of(&w3, b0 + 1).unwrap() > stamp_of(&w2, b0 + 1).unwrap());
    }

    assert_eq!(
        unsafe { libc::mprotect(base as *mut libc::c_void, BLOCK, libc::PROT_READ | libc::PROT_WRITE) },
        0
    );
    title_memory_remapped(base, BLOCK);
    let (_, w4) = writes(base, base + 3 * BLOCK).expect("arm block 0");
    assert_eq!(unsafe { libc::munmap((base + BLOCK) as *mut libc::c_void, BLOCK) }, 0);
    let (_, w5) = writes(base, base + 3 * BLOCK).expect("scan across unmapped middle hole");
    assert_eq!(stamp_of(&w5, b0), stamp_of(&w4, b0));

    // Dirty block 0 and replace middle block with an unregistered VMA without notifying watch (forces EPERM recovery under pagemap).
    unsafe {
        std::ptr::write_volatile(base as *mut u8, 0xAA);
    }
    let remapped = unsafe {
        libc::mmap(
            (base + BLOCK) as *mut libc::c_void,
            BLOCK,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
            -1,
            0,
        )
    };
    assert_eq!(remapped as usize, base + BLOCK);
    if !is_active() {
        title_memory_remapped(base + BLOCK, BLOCK);
    }
    let (_, w6) = writes(base, base + 3 * BLOCK).expect("MAP_FIXED recovers without losing block 0");
    assert!(stamp_of(&w6, b0).unwrap() > stamp_of(&w5, b0).unwrap());
    assert!(stamp_of(&w6, b0 + 1).unwrap() > stamp_of(&w5, b0 + 1).unwrap());

    let (_, w7) = writes(base, base + 3 * BLOCK).expect("clean after recovery");
    if is_active() {
        assert_eq!(w7, w6);
    }
    unsafe {
        std::ptr::write_volatile((base + BLOCK + 8) as *mut u8, 0xBB);
    }
    let (_, w8) = writes(base, base + 3 * BLOCK).expect("subsequent write to recovered middle block caught");
    assert!(stamp_of(&w8, b0 + 1).unwrap() > stamp_of(&w7, b0 + 1).unwrap());
}

#[test]
fn pagemap_per_block_fallback_on_unmapped_and_remap_promotion() {
    let _serial = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ensure_fallback_signals();
    let (_map, base) = alloc_isolated_anon(2, libc::PROT_READ | libc::PROT_WRITE);
    let _clean = RemapCleanup { addr: base, len: 2 * BLOCK };
    let b0 = base / BLOCK;
    let b1 = b0 + 1;
    assert_eq!(unsafe { libc::munmap((base + BLOCK) as *mut libc::c_void, BLOCK) }, 0);

    let (_, wu1) = writes(base + BLOCK, base + 2 * BLOCK).expect("unmapped block falls back without returning None");
    assert!(stamp_of(&wu1, b1).is_some());
    if let Some(pm) = backend() {
        assert!(pm.is_block_fallback(b1));
    }
    let (_, wu2) = writes(base + BLOCK, base + 2 * BLOCK).expect("absent fallback block stays skipped");
    assert_eq!(wu2, wu1);

    let (_, wm1) = writes(base, base + 2 * BLOCK).expect("mixed pagemap + fallback scan");
    assert!(stamp_of(&wm1, b0).is_some());
    if let Some(pm) = backend() {
        assert!(pm.is_block_registered(b0));
        assert!(pm.is_block_fallback(b1));
    }
    unsafe {
        std::ptr::write_volatile(base as *mut u8, 0x19);
    }
    let (_, wm2) = writes(base, base + 2 * BLOCK).expect("mixed scan catches write on pagemap block");
    assert!(stamp_of(&wm2, b0).unwrap() > stamp_of(&wm1, b0).unwrap());

    let mapped = unsafe {
        libc::mmap(
            (base + BLOCK) as *mut libc::c_void,
            BLOCK,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
            -1,
            0,
        )
    };
    assert_eq!(mapped as usize, base + BLOCK);
    title_memory_remapped(base + BLOCK, BLOCK);
    let (_, wp1) = writes(base + BLOCK, base + 2 * BLOCK).expect("remapped block promotes back to pagemap");
    assert!(stamp_of(&wp1, b1).unwrap() > stamp_of(&wm2, b1).unwrap());
    if let Some(pm) = backend() {
        assert!(pm.is_block_registered(b1));
        assert!(!pm.is_block_fallback(b1));
    }
}

#[test]
fn pagemap_handles_kernel_read_and_our_write() {
    let _serial = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ensure_fallback_signals();
    let (_map, base) = alloc_anon_aligned(2, libc::PROT_READ | libc::PROT_WRITE);
    let _clean = RemapCleanup { addr: base, len: 2 * BLOCK };
    let b0 = base / BLOCK;

    let (_, w1) = writes(base, base + 2 * BLOCK).expect("initial writes");
    let (_, w2) = writes(base, base + 2 * BLOCK).expect("clean writes");
    assert_eq!(w2, w1);

    let mut fds = [-1 as libc::c_int; 2];
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
    let _rfd = FdGuard(fds[0]);
    let _wfd = FdGuard(fds[1]);
    let msg = b"kernel-write-test";
    assert_eq!(unsafe { libc::write(fds[1], msg.as_ptr().cast(), msg.len()) }, msg.len() as isize);
    {
        let _w = writing(base, BLOCK);
        let n = unsafe { libc::read(fds[0], base as *mut libc::c_void, msg.len()) };
        assert_eq!(n, msg.len() as isize);
    }
    let (_, w3) = writes(base, base + 2 * BLOCK).expect("kernel read into watched page caught");
    assert!(stamp_of(&w3, b0).unwrap() > stamp_of(&w2, b0).unwrap());
    assert_eq!(stamp_of(&w3, b0 + 1), stamp_of(&w2, b0 + 1));

    our_write(base + BLOCK, BLOCK, || unsafe {
        std::ptr::write_volatile((base + BLOCK + 32) as *mut u8, 0x7A);
    });
    let (_, w4) = writes(base, base + 2 * BLOCK).expect("our_write caught");
    assert!(stamp_of(&w4, b0 + 1).unwrap() > stamp_of(&w3, b0 + 1).unwrap());

    assert_eq!(unsafe { libc::write(fds[1], msg.as_ptr().cast(), msg.len()) }, msg.len() as isize);
    kernel_write_begins(base, BLOCK);
    let n2 = unsafe { libc::read(fds[0], base as *mut libc::c_void, msg.len()) };
    assert_eq!(n2, msg.len() as isize);
    kernel_wrote(base, BLOCK);
    let (_, w5) = writes(base, base + 2 * BLOCK).expect("kernel_write_begins/kernel_wrote caught");
    assert!(stamp_of(&w5, b0).unwrap() > stamp_of(&w4, b0).unwrap());

    title_memory_view_again(base, 2 * BLOCK);
    let (_, w6) = writes(base, base + 2 * BLOCK).expect("title_memory_view_again forces re-watch");
    assert!(stamp_of(&w6, b0).unwrap() > stamp_of(&w5, b0).unwrap());
    assert!(stamp_of(&w6, b0 + 1).unwrap() > stamp_of(&w5, b0 + 1).unwrap());
}

#[test]
fn pagemap_scan_paginates_past_vec_capacity() {
    let _serial = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ensure_fallback_signals();
    const BLOCKS: usize = 36;
    let (_map, base) = alloc_anon_aligned(BLOCKS, libc::PROT_READ | libc::PROT_WRITE);
    let _clean = RemapCleanup { addr: base, len: BLOCKS * BLOCK };
    let b0 = base / BLOCK;

    let (_, w1) = writes(base, base + BLOCKS * BLOCK).expect("initial arm");
    let (_, w2) = writes(base, base + BLOCKS * BLOCK).expect("clean after arm");
    assert_eq!(w2, w1);

    // Dirty 288 non-contiguous 4 KiB pages (> SCAN_VEC_LEN=256) across all 36 blocks to exercise walk_end pagination.
    for p in (0..(BLOCKS * (BLOCK / 4096))).step_by(2) {
        unsafe {
            std::ptr::write_volatile((base + p * 4096) as *mut u8, (p & 0xFF) as u8);
        }
    }
    let (_, w3) = writes(base, base + BLOCKS * BLOCK).expect("paginated scan catches every block");
    for i in 0..BLOCKS {
        assert!(stamp_of(&w3, b0 + i).unwrap() > stamp_of(&w2, b0 + i).unwrap(), "missed block {i}");
    }
    let (_, w4) = writes(base, base + BLOCKS * BLOCK).expect("paginated scan re-arms every block");
    if is_active() {
        assert_eq!(w4, w3);
    }
}

#[test]
fn pagemap_ask_once_ask_ahead_and_wrote_batching() {
    let _serial = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ensure_fallback_signals();
    let (_map, base) = alloc_anon_aligned(4, libc::PROT_READ | libc::PROT_WRITE);
    let _clean = RemapCleanup { addr: base, len: 4 * BLOCK };
    let b0 = base / BLOCK;
    let b2 = b0 + 2;
    let ranges = [(base, base + BLOCK), (base + 2 * BLOCK, base + 3 * BLOCK)];

    ask_once(&ranges);
    if is_active() {
        assert!(kept());
        let (a1, w1) = asked(base, base + BLOCK).expect("ask_once covers first range via pagemap");
        assert!(stamp_of(&w1, b0).is_some());
        let (a2, w2) = asked(base + 2 * BLOCK, base + 3 * BLOCK).expect("ask_once covers second range");
        assert_eq!(a1, a2);
        assert!(stamp_of(&w2, b2).is_some());

        wrote(base, BLOCK);
        let (a3, w3) = writes(base, base + BLOCK).expect("wrote updates journal while kept");
        assert!(a3 > a1);
        assert_eq!(stamp_of(&w3, b0), Some(a3));
    }
    ask_once_end();
    assert!(!kept());
    assert!(asked(base, base + BLOCK).is_none());

    let (_, baseline) = writes(base, base + 4 * BLOCK).expect("baseline");
    unsafe {
        std::ptr::write_volatile((base + 2 * BLOCK + 12) as *mut u8, 0xCC);
    }
    ask_ahead(&ranges);
    if is_active() {
        let (_, wa0) = asked(base, base + BLOCK).expect("ask_ahead covers b0");
        let (_, wa2) = asked(base + 2 * BLOCK, base + 3 * BLOCK).expect("ask_ahead covers b2");
        assert_eq!(stamp_of(&wa0, b0), stamp_of(&baseline, b0));
        assert!(stamp_of(&wa2, b2).unwrap() > stamp_of(&baseline, b2).unwrap());
    }
    ask_ahead_done();
}

#[test]
fn pagemap_concurrent_writes_and_scans_never_lose_updates() {
    let _serial = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ensure_fallback_signals();
    let (_map, base) = alloc_anon_aligned(8, libc::PROT_READ | libc::PROT_WRITE);
    let _clean = RemapCleanup { addr: base, len: 8 * BLOCK };
    let b0 = base / BLOCK;
    let _ = writes(base, base + 8 * BLOCK).expect("initial arm");

    let handles: Vec<_> = (0..4usize)
        .map(|tid| {
            std::thread::spawn(move || {
                ensure_fallback_signals();
                let my_addr = base + (tid * 2) * BLOCK;
                let my_b = b0 + tid * 2;
                let mut last_stamp = stamp_of(&writes(my_addr, my_addr + 2 * BLOCK).unwrap().1, my_b).unwrap_or(0);
                for iter in 0..80u8 {
                    let off = ((iter as usize) * 4096) % BLOCK;
                    unsafe {
                        std::ptr::write_volatile((my_addr + off) as *mut u8, iter ^ (tid as u8));
                    }
                    let (_, w) = writes(my_addr, my_addr + 2 * BLOCK).expect("concurrent disjoint writes");
                    let s = stamp_of(&w, my_b).expect("block timestamp present");
                    assert!(s > last_stamp, "tid={tid} iter={iter}: lost write ({s} <= {last_stamp})");
                    last_stamp = s;
                    let _ = writes(base, base + 8 * BLOCK).expect("concurrent overlapping scan");
                }
            })
        })
        .collect();
    for h in handles {
        h.join().expect("worker thread panicked");
    }
}

#[test]
fn ask_kernel_does_not_steal_other_threads_pending_pages_with_stale_ahead_stamp() {
    if !pagemap::is_active() {
        return;
    }
    let _g = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_map_x, base_x) = alloc_anon_aligned(2, libc::PROT_READ | libc::PROT_WRITE);
    let (_map_y, base_y) = alloc_anon_aligned(2, libc::PROT_READ | libc::PROT_WRITE);
    let _clean_x = RemapCleanup { addr: base_x, len: 2 * BLOCK };
    let _clean_y = RemapCleanup { addr: base_y, len: 2 * BLOCK };
    let bx = base_x / BLOCK;
    let by = base_y / BLOCK;
    let _ = writes(base_x, base_x + 2 * BLOCK).expect("arm X");
    let _ = writes(base_y, base_y + 2 * BLOCK).expect("arm Y");
    let (stamp_x1, _) = writes(base_x, base_x + 2 * BLOCK).expect("baseline X");
    let (stamp_x_after_copy, _) = writes(base_x, base_x + 2 * BLOCK).expect("advance asked past ahead");
    let stale_ahead = stamp_x1;
    unsafe {
        std::ptr::write_volatile(base_x as *mut u8, 0x5A);
    }
    let pm = pagemap::backend().expect("pagemap backend");
    pm.scan_range_to_pending(bx, bx + 2);
    assert!(pagemap::PENDING_PAGEMAP.load(Ordering::Acquire), "X write must sit in pending queue");

    {
        let mut j = journal_write();
        let before_bx = j.written.get(&bx).copied();
        assert_ne!(before_bx, Some(stale_ahead), "test setup requires stale_ahead != prior bx stamp");
        j.ahead_asked = stale_ahead;
        assert!(ask_kernel(&mut j, by, by + 2), "ask_kernel on Y must succeed");
        assert_eq!(
            j.written.get(&bx).copied(),
            before_bx,
            "ask_kernel on Y must not touch pending page X"
        );
    }
    assert!(pagemap::PENDING_PAGEMAP.load(Ordering::Acquire), "X must remain pending for writes_linux");

    let (stamp_x2, w_x2) = writes(base_x, base_x + 2 * BLOCK).expect("second writes on X");
    let bx_stamp = stamp_of(&w_x2, bx).expect("X dirty page must be drained by writes_linux");
    assert!(
        bx_stamp > stamp_x_after_copy && bx_stamp == stamp_x2,
        "X must receive fresh stamp > stamp_x_after_copy ({bx_stamp} vs {stamp_x_after_copy}, now={stamp_x2})"
    );
}

#[test]
fn pagemap_unregistered_and_unwritten_return_zero_dirty_ranges() {
    if !pagemap::is_active() {
        return;
    }
    let _serial = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pm = pagemap::backend().expect("pagemap backend");

    let (_unreg_map, unreg_base) = alloc_isolated_anon(2, libc::PROT_READ | libc::PROT_WRITE);
    let mut unreg_hits = Vec::new();
    let unreg_res = pm.raw_scan_blocks(unreg_base, unreg_base + 2 * BLOCK, &mut unreg_hits);
    assert_eq!(unreg_res, Err(libc::EPERM), "unregistered mapping must fail PM_SCAN_CHECK_WPASYNC with EPERM");
    assert!(unreg_hits.is_empty(), "unregistered mapping must yield 0 dirty blocks, got {unreg_hits:?}");

    let (_reg_map, reg_base) = alloc_isolated_anon(2, libc::PROT_READ | libc::PROT_WRITE);
    let _clean = RemapCleanup { addr: reg_base, len: 2 * BLOCK };
    let _ = writes(reg_base, reg_base + 2 * BLOCK).expect("arm untouched mapping");
    let mut clean_hits = Vec::new();
    pm.raw_scan_blocks(reg_base, reg_base + 2 * BLOCK, &mut clean_hits)
        .expect("registered untouched scan must succeed");
    assert!(clean_hits.is_empty(), "unwritten registered mapping must yield 0 dirty blocks, got {clean_hits:?}");
}

use std::collections::BTreeMap;
use std::ffi::{CString, c_void};
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicI64, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock};

use larp_loader::linux::teb::set_last_error;

use crate::handles;

pub const PAGE_SIZE: usize = 4096;
pub const ALLOC_GRANULARITY: usize = 65536;

pub const MEM_COMMIT: u32 = 0x0000_1000;
pub const MEM_RESERVE: u32 = 0x0000_2000;
pub const MEM_REPLACE_PLACEHOLDER: u32 = 0x0000_4000;
pub const MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
pub const MEM_RESET: u32 = 0x0008_0000;
pub const MEM_RESET_UNDO: u32 = 0x0100_0000;
pub const MEM_DECOMMIT: u32 = 0x0000_4000;
pub const MEM_RELEASE: u32 = 0x0000_8000;
pub const MEM_FREE: u32 = 0x0001_0000;
pub const MEM_PRIVATE: u32 = 0x0002_0000;
pub const MEM_MAPPED: u32 = 0x0004_0000;
pub const MEM_IMAGE: u32 = 0x0100_0000;
pub const MEM_PRESERVE_PLACEHOLDER: u32 = 0x0000_0002;

pub const PAGE_NOACCESS: u32 = 0x01;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_WRITECOPY: u32 = 0x08;
pub const PAGE_EXECUTE: u32 = 0x10;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
pub const PAGE_GUARD: u32 = 0x100;

const HEAP_ZERO_MEMORY: u32 = 0x0000_0008;
const GMEM_ZEROINIT: u32 = 0x0040;
const LMEM_ZEROINIT: u32 = 0x0040;
const FILE_MAP_COPY: u32 = 0x0001;
const FILE_MAP_WRITE: u32 = 0x0002;
const FILE_MAP_READ: u32 = 0x0004;
const FILE_MAP_EXECUTE: u32 = 0x0020;
const MEM_EXTENDED_PARAM_ADDR_REQ: u64 = 1;
const USER_VA_LIMIT: usize = 0x0000_7FFF_FFFF_0000;
const PROCESS_HEAP_HANDLE: usize = 0x4845_4150_0000_0001;
const HEAP_HEADER_SIZE: usize = 16;

const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INVALID_ADDRESS: u32 = 487;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryBasicInformation {
    pub base_address: usize,
    pub allocation_base: usize,
    pub allocation_protect: u32,
    pub partition_id: u16,
    pub _pad0: u16,
    pub region_size: usize,
    pub state: u32,
    pub protect: u32,
    pub mem_type: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemExtendedParameter {
    pub type_and_reserved: u64,
    pub value: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemAddressRequirements {
    pub lowest_starting_address: usize,
    pub highest_ending_address: usize,
    pub alignment: usize,
}

#[repr(C, align(16))]
pub struct SListHeader {
    pub alignment: u64,
    pub region: u64,
}

#[repr(C)]
pub struct SListEntry {
    pub next: *mut SListEntry,
}

#[derive(Clone)]
struct VmaEntry {
    base: usize,
    len: usize,
    state: u32,
    mem_type: u32,
    protect: u32,
    alloc_base: usize,
    alloc_protect: u32,
}

struct MemfdSection {
    fd: libc::c_int,
    size: usize,
}

impl Drop for MemfdSection {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
        }
    }
}

static VMA_TABLE: LazyLock<RwLock<BTreeMap<usize, VmaEntry>>> =
    LazyLock::new(|| RwLock::new(BTreeMap::new()));
static MAPPED_VIEWS: LazyLock<RwLock<BTreeMap<usize, usize>>> =
    LazyLock::new(|| RwLock::new(BTreeMap::new()));
static GUARD_HOOK_ONCE: std::sync::Once = std::sync::Once::new();
static NEXT_HEAP_HANDLE: AtomicUsize = AtomicUsize::new(PROCESS_HEAP_HANDLE + 16);
static SLIST_LOCKS: LazyLock<[Mutex<()>; 64]> =
    LazyLock::new(|| std::array::from_fn(|_| Mutex::new(())));

const MAX_GUARD_PAGES: usize = 256;

struct GuardSlot {
    page: AtomicUsize,
    restore_prot: AtomicU32,
}

static GUARD_PAGES: [GuardSlot; MAX_GUARD_PAGES] = [const {
    GuardSlot {
        page: AtomicUsize::new(0),
        restore_prot: AtomicU32::new(0),
    }
}; MAX_GUARD_PAGES];

fn update_guard_pages(start: usize, end: usize, protect: u32) {
    let is_guard = (protect & PAGE_GUARD) != 0;
    let start_page = page_down(start);
    if !is_guard {
        for slot in &GUARD_PAGES {
            let p = slot.page.load(Ordering::Acquire);
            if p != 0 && p >= start_page && p < end {
                let _ = slot
                    .page
                    .compare_exchange(p, 0, Ordering::AcqRel, Ordering::Acquire);
            }
        }
        return;
    }
    let restore = protect & !PAGE_GUARD;
    let mut page = start_page;
    while page < end {
        let mut updated = false;
        for slot in &GUARD_PAGES {
            if slot.page.load(Ordering::Acquire) == page {
                slot.restore_prot.store(restore, Ordering::Release);
                updated = true;
                break;
            }
        }
        if !updated {
            for slot in &GUARD_PAGES {
                if slot
                    .page
                    .compare_exchange(0, page, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    slot.restore_prot.store(restore, Ordering::Release);
                    break;
                }
            }
        }
        page = page.saturating_add(PAGE_SIZE);
    }
}

fn is_guard_page_active(page: usize) -> bool {
    GUARD_PAGES
        .iter()
        .any(|slot| slot.page.load(Ordering::Acquire) == page)
}

fn page_down(addr: usize) -> usize {
    addr & !(PAGE_SIZE - 1)
}

fn align_up(val: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (val.saturating_add(align - 1)) & !(align - 1)
}

pub fn win_prot_to_posix(prot: u32) -> libc::c_int {
    if (prot & PAGE_GUARD) != 0 {
        return libc::PROT_NONE;
    }
    match prot & 0xFF {
        PAGE_NOACCESS | 0 => libc::PROT_NONE,
        PAGE_READONLY => libc::PROT_READ,
        PAGE_READWRITE | PAGE_WRITECOPY => libc::PROT_READ | libc::PROT_WRITE,
        PAGE_EXECUTE => libc::PROT_EXEC,
        PAGE_EXECUTE_READ => libc::PROT_READ | libc::PROT_EXEC,
        PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY => {
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC
        }
        _ => libc::PROT_READ | libc::PROT_WRITE,
    }
}

fn file_map_access_to_prot(access: u32) -> (libc::c_int, u32) {
    let write = (access & FILE_MAP_WRITE) != 0;
    let exec = (access & FILE_MAP_EXECUTE) != 0;
    let read = (access & FILE_MAP_READ) != 0 || write;
    match (read, write, exec) {
        (_, true, true) => (
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            PAGE_EXECUTE_READWRITE,
        ),
        (_, true, false) => (libc::PROT_READ | libc::PROT_WRITE, PAGE_READWRITE),
        (_, false, true) => (libc::PROT_READ | libc::PROT_EXEC, PAGE_EXECUTE_READ),
        (true, false, false) => (libc::PROT_READ, PAGE_READONLY),
        (false, false, false) => (libc::PROT_READ | libc::PROT_WRITE, PAGE_READWRITE),
    }
}

fn find_vma_entry<'a>(table: &'a BTreeMap<usize, VmaEntry>, addr: usize) -> Option<&'a VmaEntry> {
    let (_, entry) = table.range(..=addr).next_back()?;
    if addr < entry.base.saturating_add(entry.len) {
        Some(entry)
    } else {
        None
    }
}

fn update_vma_range(
    table: &mut BTreeMap<usize, VmaEntry>,
    start: usize,
    end: usize,
    new_state: Option<u32>,
    new_protect: u32,
) -> Option<u32> {
    let keys: Vec<usize> = table
        .range(..end)
        .filter(|(_, v)| v.base.saturating_add(v.len) > start)
        .map(|(&k, _)| k)
        .collect();
    if keys.is_empty() {
        return None;
    }

    let mut first_old_protect = None;
    for key in keys {
        let Some(v) = table.remove(&key) else {
            continue;
        };
        let v_end = v.base.saturating_add(v.len);
        let ov_start = start.max(v.base);
        let ov_end = end.min(v_end);
        if first_old_protect.is_none() {
            first_old_protect = Some(v.protect);
        }
        if v.base < ov_start {
            table.insert(
                v.base,
                VmaEntry {
                    base: v.base,
                    len: ov_start - v.base,
                    ..v
                },
            );
        }
        table.insert(
            ov_start,
            VmaEntry {
                base: ov_start,
                len: ov_end - ov_start,
                state: new_state.unwrap_or(v.state),
                protect: new_protect,
                ..v
            },
        );
        if ov_end < v_end {
            table.insert(
                ov_end,
                VmaEntry {
                    base: ov_end,
                    len: v_end - ov_end,
                    ..v
                },
            );
        }
    }
    first_old_protect
}

pub fn register_image_vma(base: usize, size: usize, protect: u32) {
    let len = align_up(size.max(PAGE_SIZE), PAGE_SIZE);
    let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
    table.insert(
        base,
        VmaEntry {
            base,
            len,
            state: MEM_COMMIT,
            mem_type: MEM_IMAGE,
            protect,
            alloc_base: base,
            alloc_protect: protect,
        },
    );
}

pub fn query_vma(addr: usize) -> Option<(usize, usize, u32, u32)> {
    let table = VMA_TABLE.read().unwrap_or_else(|e| e.into_inner());
    let entry = find_vma_entry(&table, addr)?;
    Some((entry.base, entry.len, entry.state, entry.protect))
}

pub fn try_handle_guard_page_fault(fault_addr: usize) -> bool {
    let page = page_down(fault_addr);
    if page == 0 {
        return false;
    }
    for slot in &GUARD_PAGES {
        if slot.page.load(Ordering::Acquire) == page {
            let new_protect = slot.restore_prot.load(Ordering::Acquire);
            if slot
                .page
                .compare_exchange(page, 0, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                let rc = unsafe {
                    libc::mprotect(
                        page as *mut c_void,
                        PAGE_SIZE,
                        win_prot_to_posix(new_protect),
                    )
                };
                return rc == 0;
            }
        }
    }
    false
}

fn ensure_guard_hook() {
    GUARD_HOOK_ONCE.call_once(|| {
        larp_loader::linux::signal::set_guard_fault_hook(try_handle_guard_page_fault);
    });
}

pub fn init_vma_hook() {
    larp_loader::linux::mmap::set_external_vma_query(query_vma);
    ensure_guard_hook();
}

fn mmap_constrained(
    len: usize,
    prot: libc::c_int,
    lowest: usize,
    highest: usize,
    alignment: usize,
) -> Option<usize> {
    let align = if alignment.is_power_of_two() && alignment >= ALLOC_GRANULARITY {
        alignment
    } else {
        ALLOC_GRANULARITY
    };
    let has_bounds = lowest != 0 || highest != 0;
    if !has_bounds && align <= PAGE_SIZE {
        let p = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        return (p != libc::MAP_FAILED).then_some(p as usize);
    }

    if !has_bounds {
        let extra = len.checked_add(align)?;
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                extra,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return None;
        }
        let raw_addr = raw as usize;
        let aligned = align_up(raw_addr, align);
        let head = aligned - raw_addr;
        let tail_start = aligned + len;
        let tail = (raw_addr + extra).saturating_sub(tail_start);
        if head > 0 {
            unsafe {
                libc::munmap(raw, head);
            }
        }
        if tail > 0 {
            unsafe {
                libc::munmap(tail_start as *mut c_void, tail);
            }
        }
        return Some(aligned);
    }

    let lo = align_up(lowest.max(ALLOC_GRANULARITY), align);
    let hi = if highest == 0 {
        USER_VA_LIMIT
    } else {
        highest.min(USER_VA_LIMIT)
    };
    if lo.saturating_add(len) > hi {
        return None;
    }

    let table = VMA_TABLE.read().unwrap_or_else(|e| e.into_inner());
    let mut cand = lo;
    let step = align.max(ALLOC_GRANULARITY);
    while cand.saturating_add(len) <= hi {
        if let Some((_, existing)) = table.range(..cand.saturating_add(len)).next_back() {
            let ex_end = existing.base.saturating_add(existing.len);
            if ex_end > cand {
                cand = align_up(ex_end, step);
                continue;
            }
        }
        let p = unsafe {
            libc::mmap(
                cand as *mut c_void,
                len,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if p != libc::MAP_FAILED {
            return Some(p as usize);
        }
        cand = cand.saturating_add(step);
    }
    None
}

pub fn virtual_alloc2(
    addr: usize,
    size: usize,
    alloc_type: u32,
    lowest: usize,
    highest: usize,
    alignment: usize,
    protect: u32,
) -> usize {
    if size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }

    let is_reserve = (alloc_type & (MEM_RESERVE | MEM_RESERVE_PLACEHOLDER)) != 0;
    let is_commit = (alloc_type & MEM_COMMIT) != 0;
    let is_reset = (alloc_type & (MEM_RESET | MEM_RESET_UNDO)) != 0;

    if is_reset && !is_reserve && !is_commit {
        if addr == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let start = page_down(addr);
        let end = align_up(addr.saturating_add(size), PAGE_SIZE);
        let len = end.saturating_sub(start);
        if (alloc_type & MEM_RESET) != 0 && len > 0 {
            unsafe {
                libc::madvise(start as *mut c_void, len, libc::MADV_DONTNEED);
            }
        }
        return start;
    }

    if (protect & PAGE_GUARD) != 0 {
        ensure_guard_hook();
    }

    if is_commit && !is_reserve && addr != 0 {
        let start = page_down(addr);
        let end = align_up(addr.saturating_add(size), PAGE_SIZE);
        let len = end - start;
        let posix_prot = win_prot_to_posix(protect);
        let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
        let rc = unsafe { libc::mprotect(start as *mut c_void, len, posix_prot) };
        if rc != 0 {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        }
        update_guard_pages(start, end, protect);
        let _ = update_vma_range(&mut table, start, end, Some(MEM_COMMIT), protect);
        return start;
    }

    let len = align_up(size, PAGE_SIZE);
    let state = if is_commit { MEM_COMMIT } else { MEM_RESERVE };
    let eff_protect = if is_commit { protect } else { PAGE_NOACCESS };
    let posix_prot = if is_commit {
        win_prot_to_posix(protect)
    } else {
        libc::PROT_NONE
    };

    let mapped = if addr != 0 {
        let target = page_down(addr);
        let p = unsafe {
            libc::mmap(
                target as *mut c_void,
                len,
                posix_prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            None
        } else {
            Some(p as usize)
        }
    } else {
        mmap_constrained(len, posix_prot, lowest, highest, alignment)
    };

    let Some(base) = mapped else {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return 0;
    };

    let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
    update_guard_pages(base, base.saturating_add(len), eff_protect);
    table.insert(
        base,
        VmaEntry {
            base,
            len,
            state,
            mem_type: MEM_PRIVATE,
            protect: eff_protect,
            alloc_base: base,
            alloc_protect: protect,
        },
    );
    base
}

pub fn virtual_free(addr: usize, size: usize, free_type: u32) -> bool {
    if addr == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return false;
    }

    const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
    const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;
    if (free_type & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS)) != 0 {
        if (free_type & MEM_PRESERVE_PLACEHOLDER) != 0 && size != 0 {
            let start = page_down(addr);
            let end = align_up(addr.saturating_add(size), PAGE_SIZE);
            if end > start {
                let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
                unsafe {
                    libc::madvise(start as *mut c_void, end - start, libc::MADV_DONTNEED);
                    libc::mprotect(start as *mut c_void, end - start, libc::PROT_NONE);
                }
                update_guard_pages(start, end, 0);
                let _ = update_vma_range(&mut table, start, end, Some(MEM_RESERVE), 0);
            }
        }
        return true;
    }

    if (free_type & MEM_RELEASE) != 0 {
        let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
        let alloc_base = match find_vma_entry(&table, addr) {
            Some(e) => e.alloc_base,
            None => {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
        };
        let keys: Vec<usize> = table
            .values()
            .filter(|v| v.alloc_base == alloc_base)
            .map(|v| v.base)
            .collect();
        let mut min_base = usize::MAX;
        let mut max_end = 0usize;
        for k in keys {
            if let Some(v) = table.remove(&k) {
                min_base = min_base.min(v.base);
                max_end = max_end.max(v.base.saturating_add(v.len));
            }
        }
        drop(table);
        if min_base < max_end {
            update_guard_pages(min_base, max_end, 0);
            unsafe {
                libc::munmap(min_base as *mut c_void, max_end - min_base);
            }
        }
        return true;
    }

    if (free_type & MEM_DECOMMIT) != 0 {
        let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
        let (start, end) = if size == 0 {
            let Some(e) = find_vma_entry(&table, addr) else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            let ab = e.alloc_base;
            let mut lo = usize::MAX;
            let mut hi = 0usize;
            for v in table.values().filter(|v| v.alloc_base == ab) {
                lo = lo.min(v.base);
                hi = hi.max(v.base.saturating_add(v.len));
            }
            (lo, hi)
        } else {
            (
                page_down(addr),
                align_up(addr.saturating_add(size), PAGE_SIZE),
            )
        };
        let len = end.saturating_sub(start);
        if len == 0 {
            return true;
        }
        let rc = unsafe {
            libc::madvise(start as *mut c_void, len, libc::MADV_DONTNEED);
            libc::mprotect(start as *mut c_void, len, libc::PROT_NONE)
        };
        if rc != 0 {
            set_last_error(ERROR_INVALID_ADDRESS);
            return false;
        }
        update_guard_pages(start, end, 0);
        let _ = update_vma_range(&mut table, start, end, Some(MEM_RESERVE), 0);
        return true;
    }

    set_last_error(ERROR_INVALID_PARAMETER);
    false
}

pub fn virtual_protect(addr: usize, size: usize, new_protect: u32) -> Option<u32> {
    if addr == 0 || size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return None;
    }
    if (new_protect & PAGE_GUARD) != 0 {
        ensure_guard_hook();
    }
    let start = page_down(addr);
    let end = align_up(addr.saturating_add(size), PAGE_SIZE);
    let len = end - start;
    let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
    let adding_guard = (new_protect & PAGE_GUARD) != 0;
    if adding_guard {
        update_guard_pages(start, end, new_protect);
    }
    let rc = unsafe { libc::mprotect(start as *mut c_void, len, win_prot_to_posix(new_protect)) };
    if rc != 0 {
        if adding_guard {
            update_guard_pages(start, end, 0);
        }
        set_last_error(ERROR_INVALID_ADDRESS);
        return None;
    }
    if !adding_guard {
        update_guard_pages(start, end, new_protect);
    }
    let old = update_vma_range(&mut table, start, end, None, new_protect).unwrap_or(PAGE_READWRITE);
    Some(old)
}

pub fn virtual_query(addr: usize) -> MemoryBasicInformation {
    let table = VMA_TABLE.read().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = find_vma_entry(&table, addr) {
        let base = page_down(addr);
        let end = entry.base.saturating_add(entry.len);
        let mut protect = entry.protect;
        if (protect & PAGE_GUARD) != 0 && !is_guard_page_active(base) {
            protect &= !PAGE_GUARD;
        }
        return MemoryBasicInformation {
            base_address: base,
            allocation_base: entry.alloc_base,
            allocation_protect: entry.alloc_protect,
            partition_id: 0,
            _pad0: 0,
            region_size: end.saturating_sub(base),
            state: entry.state,
            protect,
            mem_type: entry.mem_type,
            _pad1: 0,
        };
    }

    let base = page_down(addr);
    let next_base = table
        .range(base..)
        .next()
        .map(|(&k, _)| k)
        .unwrap_or(USER_VA_LIMIT);
    MemoryBasicInformation {
        base_address: base,
        allocation_base: 0,
        allocation_protect: 0,
        partition_id: 0,
        _pad0: 0,
        region_size: next_base.saturating_sub(base),
        state: MEM_FREE,
        protect: PAGE_NOACCESS,
        mem_type: 0,
        _pad1: 0,
    }
}

fn heap_alloc_raw(size: usize, zero: bool) -> *mut c_void {
    let total = match size.checked_add(HEAP_HEADER_SIZE) {
        Some(n) => n,
        None => {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return ptr::null_mut();
        }
    };
    let raw = if zero {
        unsafe { libc::calloc(1, total) }
    } else {
        unsafe { libc::malloc(total) }
    };
    if raw.is_null() {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    }
    unsafe {
        *(raw as *mut usize) = size;
        raw.cast::<u8>().add(HEAP_HEADER_SIZE).cast::<c_void>()
    }
}

fn heap_realloc_raw(ptr_in: *mut c_void, new_size: usize, zero: bool) -> *mut c_void {
    if ptr_in.is_null() {
        return heap_alloc_raw(new_size, zero);
    }
    let old_raw = unsafe { ptr_in.cast::<u8>().sub(HEAP_HEADER_SIZE).cast::<c_void>() };
    let old_size = unsafe { *(old_raw as *const usize) };
    let total = match new_size.checked_add(HEAP_HEADER_SIZE) {
        Some(n) => n,
        None => {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return ptr::null_mut();
        }
    };
    let new_raw = unsafe { libc::realloc(old_raw, total) };
    if new_raw.is_null() {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    }
    unsafe {
        *(new_raw as *mut usize) = new_size;
        let user_ptr = new_raw.cast::<u8>().add(HEAP_HEADER_SIZE);
        if zero && new_size > old_size {
            ptr::write_bytes(user_ptr.add(old_size), 0, new_size - old_size);
        }
        user_ptr.cast::<c_void>()
    }
}

fn heap_free_raw(ptr_in: *mut c_void) {
    if ptr_in.is_null() {
        return;
    }
    unsafe {
        let raw = ptr_in.cast::<u8>().sub(HEAP_HEADER_SIZE).cast::<c_void>();
        libc::free(raw);
    }
}

fn heap_size_raw(ptr_in: *const c_void) -> usize {
    if ptr_in.is_null() {
        return usize::MAX;
    }
    unsafe {
        let raw = ptr_in.cast::<u8>().sub(HEAP_HEADER_SIZE).cast::<usize>();
        *raw
    }
}

fn slist_lock(head: *const SListHeader) -> std::sync::MutexGuard<'static, ()> {
    let idx = ((head as usize) >> 4) & 63;
    SLIST_LOCKS[idx].lock().unwrap_or_else(|e| e.into_inner())
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualAlloc(
    addr: *mut c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
) -> *mut c_void {
    virtual_alloc2(addr as usize, size, alloc_type, 0, 0, 0, protect) as *mut c_void
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualAllocEx(
    _process: usize,
    addr: *mut c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
) -> *mut c_void {
    virtual_alloc2(addr as usize, size, alloc_type, 0, 0, 0, protect) as *mut c_void
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualAlloc2(
    _process: usize,
    base_address: *mut c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
    ext_params: *mut MemExtendedParameter,
    param_count: u32,
) -> *mut c_void {
    let mut lowest = 0usize;
    let mut highest = 0usize;
    let mut alignment = 0usize;
    if !ext_params.is_null() && param_count > 0 {
        let params = unsafe { std::slice::from_raw_parts(ext_params, param_count as usize) };
        for p in params {
            if (p.type_and_reserved & 0xFF) == MEM_EXTENDED_PARAM_ADDR_REQ && p.value != 0 {
                let req = unsafe { &*(p.value as *const MemAddressRequirements) };
                lowest = req.lowest_starting_address;
                highest = req.highest_ending_address;
                alignment = req.alignment;
            }
        }
    }
    virtual_alloc2(
        base_address as usize,
        size,
        alloc_type,
        lowest,
        highest,
        alignment,
        protect,
    ) as *mut c_void
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32 {
    i32::from(virtual_free(addr as usize, size, free_type))
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualFreeEx(
    _process: usize,
    addr: *mut c_void,
    size: usize,
    free_type: u32,
) -> i32 {
    i32::from(virtual_free(addr as usize, size, free_type))
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualProtect(
    addr: *mut c_void,
    size: usize,
    new_protect: u32,
    old_protect: *mut u32,
) -> i32 {
    let Some(old) = virtual_protect(addr as usize, size, new_protect) else {
        return 0;
    };
    if !old_protect.is_null() {
        unsafe {
            *old_protect = old;
        }
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualProtectEx(
    _process: usize,
    addr: *mut c_void,
    size: usize,
    new_protect: u32,
    old_protect: *mut u32,
) -> i32 {
    unsafe { VirtualProtect(addr, size, new_protect, old_protect) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualQuery(
    addr: *const c_void,
    buf: *mut MemoryBasicInformation,
    len: usize,
) -> usize {
    let need = std::mem::size_of::<MemoryBasicInformation>();
    if buf.is_null() || len < need {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let info = virtual_query(addr as usize);
    unsafe {
        *buf = info;
    }
    need
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualQueryEx(
    _process: usize,
    addr: *const c_void,
    buf: *mut MemoryBasicInformation,
    len: usize,
) -> usize {
    unsafe { VirtualQuery(addr, buf, len) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualLock(_addr: *mut c_void, _size: usize) -> i32 {
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualUnlock(_addr: *mut c_void, _size: usize) -> i32 {
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn FlushInstructionCache(
    _process: usize,
    _base: *const c_void,
    _size: usize,
) -> i32 {
    1
}

fn create_memfd_mapping(max_high: u32, max_low: u32) -> usize {
    let size = ((u64::from(max_high) << 32) | u64::from(max_low)) as usize;
    let aligned = align_up(size.max(PAGE_SIZE), PAGE_SIZE);
    let name = CString::new("larp_xmem").unwrap();
    let fd = unsafe {
        libc::syscall(libc::SYS_memfd_create, name.as_ptr(), libc::MFD_CLOEXEC) as libc::c_int
    };
    if fd < 0 {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return 0;
    }
    let rc = unsafe { libc::ftruncate(fd, aligned as libc::off_t) };
    if rc != 0 {
        unsafe {
            libc::close(fd);
        }
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return 0;
    }
    handles::insert_custom(Arc::new(MemfdSection { fd, size: aligned }))
}

fn create_file_mapping(file: usize, protect: u32, max_high: u32, max_low: u32) -> usize {
    if file != 0 && file != handles::INVALID_HANDLE_VALUE {
        let Some((fd, file_size)) = crate::kernel_fs::dup_file_fd_and_size(file) else {
            set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        let req_size = ((u64::from(max_high) << 32) | u64::from(max_low)) as usize;
        let map_size = if req_size == 0 {
            file_size as usize
        } else {
            req_size
        };
        if map_size == 0 {
            unsafe { libc::close(fd) };
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let base_prot = protect & 0xFF;
        if req_size > file_size as usize
            && matches!(base_prot, PAGE_READWRITE | PAGE_EXECUTE_READWRITE)
            && unsafe { libc::ftruncate(fd, req_size as libc::off_t) } != 0
        {
            unsafe { libc::close(fd) };
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return 0;
        }
        return handles::insert_custom(Arc::new(MemfdSection { fd, size: map_size }));
    }
    create_memfd_mapping(max_high, max_low)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateFileMappingW(
    file: usize,
    _sa: *const c_void,
    protect: u32,
    max_high: u32,
    max_low: u32,
    _name: *const u16,
) -> usize {
    create_file_mapping(file, protect, max_high, max_low)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateFileMappingA(
    file: usize,
    _sa: *const c_void,
    protect: u32,
    max_high: u32,
    max_low: u32,
    _name: *const i8,
) -> usize {
    create_file_mapping(file, protect, max_high, max_low)
}

fn map_view_internal(
    mapping: usize,
    base_hint: usize,
    offset: u64,
    view_size: usize,
    alloc_type: u32,
    posix_prot: libc::c_int,
    win_prot: u32,
    copy_on_write: bool,
) -> *mut c_void {
    let Some(sec) = handles::get_custom::<MemfdSection>(mapping) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return ptr::null_mut();
    };
    let len = if view_size == 0 {
        align_up(sec.size.saturating_sub(offset as usize), PAGE_SIZE)
    } else {
        align_up(view_size, PAGE_SIZE)
    };
    if len == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let replace_placeholder = base_hint != 0 && (alloc_type & MEM_REPLACE_PLACEHOLDER) != 0;
    let mut flags = if copy_on_write {
        libc::MAP_PRIVATE
    } else {
        libc::MAP_SHARED
    };
    if base_hint != 0 {
        if replace_placeholder {
            flags |= libc::MAP_FIXED;
        } else {
            flags |= libc::MAP_FIXED_NOREPLACE;
        }
    }
    let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
    if replace_placeholder {
        let Some(existing) = find_vma_entry(&table, base_hint) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return ptr::null_mut();
        };
        let end = base_hint.saturating_add(len);
        if existing.state != MEM_RESERVE || end > existing.base.saturating_add(existing.len) {
            set_last_error(ERROR_INVALID_ADDRESS);
            return ptr::null_mut();
        }
    }
    let mapped = unsafe {
        libc::mmap(
            base_hint as *mut c_void,
            len,
            posix_prot,
            flags,
            sec.fd,
            offset as libc::off_t,
        )
    };
    if mapped == libc::MAP_FAILED {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    }
    let base = mapped as usize;
    let _ = update_vma_range(
        &mut table,
        base,
        base.saturating_add(len),
        Some(MEM_COMMIT),
        win_prot,
    );
    table.insert(
        base,
        VmaEntry {
            base,
            len,
            state: MEM_COMMIT,
            mem_type: MEM_MAPPED,
            protect: win_prot,
            alloc_base: base,
            alloc_protect: win_prot,
        },
    );
    drop(table);
    {
        let mut views = MAPPED_VIEWS.write().unwrap_or_else(|e| e.into_inner());
        views.insert(base, len);
    }
    mapped
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn MapViewOfFile(
    mapping: usize,
    desired_access: u32,
    offset_high: u32,
    offset_low: u32,
    bytes_to_map: usize,
) -> *mut c_void {
    let offset = (u64::from(offset_high) << 32) | u64::from(offset_low);
    let (posix_prot, win_prot) = file_map_access_to_prot(desired_access);
    let cow = (desired_access & FILE_MAP_COPY) != 0;
    map_view_internal(mapping, 0, offset, bytes_to_map, 0, posix_prot, win_prot, cow)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn MapViewOfFileEx(
    mapping: usize,
    desired_access: u32,
    offset_high: u32,
    offset_low: u32,
    bytes_to_map: usize,
    base_address: *mut c_void,
) -> *mut c_void {
    let offset = (u64::from(offset_high) << 32) | u64::from(offset_low);
    let (posix_prot, win_prot) = file_map_access_to_prot(desired_access);
    let cow = (desired_access & FILE_MAP_COPY) != 0;
    map_view_internal(
        mapping,
        base_address as usize,
        offset,
        bytes_to_map,
        0,
        posix_prot,
        win_prot,
        cow,
    )
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn MapViewOfFile3(
    mapping: usize,
    _process: usize,
    base_address: *mut c_void,
    offset: u64,
    view_size: usize,
    alloc_type: u32,
    page_protection: u32,
    _ext_params: *mut MemExtendedParameter,
    _param_count: u32,
) -> *mut c_void {
    let posix_prot = win_prot_to_posix(page_protection);
    let cow = matches!(page_protection & 0xFF, PAGE_WRITECOPY | PAGE_EXECUTE_WRITECOPY);
    map_view_internal(
        mapping,
        base_address as usize,
        offset,
        view_size,
        alloc_type,
        posix_prot,
        page_protection,
        cow,
    )
}

fn unmap_view_internal(base_addr: usize, flags: u32) -> i32 {
    if base_addr == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let view_len = {
        let mut views = MAPPED_VIEWS.write().unwrap_or_else(|e| e.into_inner());
        views.remove(&base_addr)
    };
    let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
    let keys: Vec<usize> = table
        .values()
        .filter(|v| v.alloc_base == base_addr && v.mem_type == MEM_MAPPED)
        .map(|v| v.base)
        .collect();
    let mut alloc_protect = PAGE_NOACCESS;
    let mut max_end = base_addr;
    for k in &keys {
        if let Some(v) = table.remove(k) {
            alloc_protect = v.alloc_protect;
            max_end = max_end.max(v.base.saturating_add(v.len));
        }
    }
    let full_len = match view_len {
        Some(len) => len,
        None if max_end > base_addr => max_end - base_addr,
        None => {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        }
    };
    if (flags & MEM_PRESERVE_PLACEHOLDER) != 0 {
        unsafe {
            libc::mmap(
                base_addr as *mut c_void,
                full_len,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                -1,
                0,
            );
        }
        table.insert(
            base_addr,
            VmaEntry {
                base: base_addr,
                len: full_len,
                state: MEM_RESERVE,
                mem_type: MEM_PRIVATE,
                protect: PAGE_NOACCESS,
                alloc_base: base_addr,
                alloc_protect,
            },
        );
    } else {
        drop(table);
        unsafe {
            libc::munmap(base_addr as *mut c_void, full_len);
        }
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn UnmapViewOfFile(base_addr: *const c_void) -> i32 {
    unmap_view_internal(base_addr as usize, 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn UnmapViewOfFile2(
    _process: usize,
    base_addr: *mut c_void,
    unmap_flags: u32,
) -> i32 {
    unmap_view_internal(base_addr as usize, unmap_flags)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn UnmapViewOfFileEx(base_addr: *mut c_void, unmap_flags: u32) -> i32 {
    unmap_view_internal(base_addr as usize, unmap_flags)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn FlushViewOfFile(addr: *const c_void, bytes: usize) -> i32 {
    if addr.is_null() {
        return 1;
    }
    let start = page_down(addr as usize);
    let len = align_up(bytes.max(PAGE_SIZE), PAGE_SIZE);
    unsafe {
        libc::msync(start as *mut c_void, len, libc::MS_SYNC);
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn GetProcessHeap() -> usize {
    PROCESS_HEAP_HANDLE
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapCreate(
    _options: u32,
    _initial_size: usize,
    _max_size: usize,
) -> usize {
    NEXT_HEAP_HANDLE.fetch_add(16, Ordering::Relaxed)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapDestroy(_heap: usize) -> i32 {
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapAlloc(_heap: usize, flags: u32, bytes: usize) -> *mut c_void {
    heap_alloc_raw(bytes, (flags & HEAP_ZERO_MEMORY) != 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapReAlloc(
    _heap: usize,
    flags: u32,
    mem: *mut c_void,
    bytes: usize,
) -> *mut c_void {
    heap_realloc_raw(mem, bytes, (flags & HEAP_ZERO_MEMORY) != 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapFree(_heap: usize, _flags: u32, mem: *mut c_void) -> i32 {
    heap_free_raw(mem);
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapSize(_heap: usize, _flags: u32, mem: *const c_void) -> usize {
    heap_size_raw(mem)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapValidate(_heap: usize, _flags: u32, _mem: *const c_void) -> i32 {
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapCompact(_heap: usize, _flags: u32) -> usize {
    0
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapSetInformation(
    _heap: usize,
    _info_class: i32,
    _info: *const c_void,
    _info_len: usize,
) -> i32 {
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn GlobalAlloc(flags: u32, bytes: usize) -> *mut c_void {
    heap_alloc_raw(bytes, (flags & GMEM_ZEROINIT) != 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn GlobalReAlloc(
    mem: *mut c_void,
    bytes: usize,
    flags: u32,
) -> *mut c_void {
    heap_realloc_raw(mem, bytes, (flags & GMEM_ZEROINIT) != 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn GlobalFree(mem: *mut c_void) -> *mut c_void {
    heap_free_raw(mem);
    ptr::null_mut()
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn GlobalLock(mem: *mut c_void) -> *mut c_void {
    mem
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn GlobalUnlock(_mem: *mut c_void) -> i32 {
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn GlobalSize(mem: *const c_void) -> usize {
    if mem.is_null() { 0 } else { heap_size_raw(mem) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn LocalAlloc(flags: u32, bytes: usize) -> *mut c_void {
    heap_alloc_raw(bytes, (flags & LMEM_ZEROINIT) != 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn LocalReAlloc(
    mem: *mut c_void,
    bytes: usize,
    flags: u32,
) -> *mut c_void {
    heap_realloc_raw(mem, bytes, (flags & LMEM_ZEROINIT) != 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn LocalFree(mem: *mut c_void) -> *mut c_void {
    heap_free_raw(mem);
    ptr::null_mut()
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn LocalLock(mem: *mut c_void) -> *mut c_void {
    mem
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn LocalUnlock(_mem: *mut c_void) -> i32 {
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn LocalSize(mem: *const c_void) -> usize {
    if mem.is_null() { 0 } else { heap_size_raw(mem) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitializeSListHead(head: *mut SListHeader) {
    if !head.is_null() {
        unsafe {
            (*head).alignment = 0;
            (*head).region = 0;
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedFlushSList(head: *mut SListHeader) -> *mut SListEntry {
    if head.is_null() {
        return ptr::null_mut();
    }
    let _g = slist_lock(head);
    unsafe {
        let first = (*head).region as *mut SListEntry;
        (*head).region = 0;
        (*head).alignment = 0;
        first
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedPopEntrySList(head: *mut SListHeader) -> *mut SListEntry {
    if head.is_null() {
        return ptr::null_mut();
    }
    let _g = slist_lock(head);
    unsafe {
        let first = (*head).region as *mut SListEntry;
        if first.is_null() {
            return ptr::null_mut();
        }
        (*head).region = (*first).next as u64;
        (*head).alignment = (*head).alignment.saturating_sub(1);
        first
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedPushEntrySList(
    head: *mut SListHeader,
    entry: *mut SListEntry,
) -> *mut SListEntry {
    if head.is_null() || entry.is_null() {
        return ptr::null_mut();
    }
    let _g = slist_lock(head);
    unsafe {
        let prev = (*head).region as *mut SListEntry;
        (*entry).next = prev;
        (*head).region = entry as u64;
        (*head).alignment = (*head).alignment.wrapping_add(1);
        prev
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedPushListSListEx(
    head: *mut SListHeader,
    list: *mut SListEntry,
    list_end: *mut SListEntry,
    count: u32,
) -> *mut SListEntry {
    if head.is_null() || list.is_null() || list_end.is_null() {
        return ptr::null_mut();
    }
    let _g = slist_lock(head);
    unsafe {
        let prev = (*head).region as *mut SListEntry;
        (*list_end).next = prev;
        (*head).region = list as u64;
        (*head).alignment = (*head).alignment.wrapping_add(u64::from(count));
        prev
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn QueryDepthSList(head: *const SListHeader) -> u16 {
    if head.is_null() {
        return 0;
    }
    let _g = slist_lock(head);
    unsafe { ((*head).alignment & 0xFFFF) as u16 }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedIncrement(addend: *mut i32) -> i32 {
    unsafe { (*(addend as *const AtomicI32)).fetch_add(1, Ordering::SeqCst) + 1 }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedDecrement(addend: *mut i32) -> i32 {
    unsafe { (*(addend as *const AtomicI32)).fetch_sub(1, Ordering::SeqCst) - 1 }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedExchange(target: *mut i32, value: i32) -> i32 {
    unsafe { (*(target as *const AtomicI32)).swap(value, Ordering::SeqCst) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedExchangeAdd(addend: *mut i32, value: i32) -> i32 {
    unsafe { (*(addend as *const AtomicI32)).fetch_add(value, Ordering::SeqCst) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedCompareExchange(
    dest: *mut i32,
    exchange: i32,
    comparand: i32,
) -> i32 {
    unsafe {
        match (*(dest as *const AtomicI32)).compare_exchange(
            comparand,
            exchange,
            Ordering::SeqCst,
            Ordering::SeqCst,
        ) {
            Ok(v) | Err(v) => v,
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedIncrement64(addend: *mut i64) -> i64 {
    unsafe { (*(addend as *const AtomicI64)).fetch_add(1, Ordering::SeqCst) + 1 }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedDecrement64(addend: *mut i64) -> i64 {
    unsafe { (*(addend as *const AtomicI64)).fetch_sub(1, Ordering::SeqCst) - 1 }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedExchange64(target: *mut i64, value: i64) -> i64 {
    unsafe { (*(target as *const AtomicI64)).swap(value, Ordering::SeqCst) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedExchangeAdd64(addend: *mut i64, value: i64) -> i64 {
    unsafe { (*(addend as *const AtomicI64)).fetch_add(value, Ordering::SeqCst) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedCompareExchange64(
    dest: *mut i64,
    exchange: i64,
    comparand: i64,
) -> i64 {
    unsafe {
        match (*(dest as *const AtomicI64)).compare_exchange(
            comparand,
            exchange,
            Ordering::SeqCst,
            Ordering::SeqCst,
        ) {
            Ok(v) | Err(v) => v,
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedExchangePointer(
    target: *mut *mut c_void,
    value: *mut c_void,
) -> *mut c_void {
    unsafe {
        (*(target as *const AtomicUsize)).swap(value as usize, Ordering::SeqCst) as *mut c_void
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedCompareExchangePointer(
    dest: *mut *mut c_void,
    exchange: *mut c_void,
    comparand: *mut c_void,
) -> *mut c_void {
    unsafe {
        let res = (*(dest as *const AtomicUsize)).compare_exchange(
            comparand as usize,
            exchange as usize,
            Ordering::SeqCst,
            Ordering::SeqCst,
        );
        match res {
            Ok(v) | Err(v) => v as *mut c_void,
        }
    }
}

pub fn resolve(name: &str) -> Option<usize> {
    match name {
        "VirtualAlloc" | "VirtualAllocFromApp" => Some(VirtualAlloc as *const () as usize),
        "VirtualAllocEx" => Some(VirtualAllocEx as *const () as usize),
        "VirtualAlloc2" => Some(VirtualAlloc2 as *const () as usize),
        "VirtualFree" => Some(VirtualFree as *const () as usize),
        "VirtualFreeEx" => Some(VirtualFreeEx as *const () as usize),
        "VirtualProtect" | "VirtualProtectFromApp" => Some(VirtualProtect as *const () as usize),
        "VirtualProtectEx" => Some(VirtualProtectEx as *const () as usize),
        "VirtualQuery" => Some(VirtualQuery as *const () as usize),
        "VirtualQueryEx" => Some(VirtualQueryEx as *const () as usize),
        "VirtualLock" => Some(VirtualLock as *const () as usize),
        "VirtualUnlock" => Some(VirtualUnlock as *const () as usize),
        "FlushInstructionCache" => Some(FlushInstructionCache as *const () as usize),
        "CreateFileMappingW" => Some(CreateFileMappingW as *const () as usize),
        "CreateFileMappingA" => Some(CreateFileMappingA as *const () as usize),
        "MapViewOfFile" => Some(MapViewOfFile as *const () as usize),
        "MapViewOfFileEx" => Some(MapViewOfFileEx as *const () as usize),
        "MapViewOfFile3" => Some(MapViewOfFile3 as *const () as usize),
        "UnmapViewOfFile" => Some(UnmapViewOfFile as *const () as usize),
        "UnmapViewOfFile2" => Some(UnmapViewOfFile2 as *const () as usize),
        "UnmapViewOfFileEx" => Some(UnmapViewOfFileEx as *const () as usize),
        "FlushViewOfFile" => Some(FlushViewOfFile as *const () as usize),
        "GetProcessHeap" => Some(GetProcessHeap as *const () as usize),
        "HeapCreate" => Some(HeapCreate as *const () as usize),
        "HeapDestroy" => Some(HeapDestroy as *const () as usize),
        "HeapAlloc" => Some(HeapAlloc as *const () as usize),
        "HeapReAlloc" => Some(HeapReAlloc as *const () as usize),
        "HeapFree" => Some(HeapFree as *const () as usize),
        "HeapSize" => Some(HeapSize as *const () as usize),
        "HeapValidate" => Some(HeapValidate as *const () as usize),
        "HeapCompact" => Some(HeapCompact as *const () as usize),
        "HeapSetInformation" => Some(HeapSetInformation as *const () as usize),
        "GlobalAlloc" => Some(GlobalAlloc as *const () as usize),
        "GlobalReAlloc" => Some(GlobalReAlloc as *const () as usize),
        "GlobalFree" => Some(GlobalFree as *const () as usize),
        "GlobalLock" => Some(GlobalLock as *const () as usize),
        "GlobalUnlock" => Some(GlobalUnlock as *const () as usize),
        "GlobalSize" => Some(GlobalSize as *const () as usize),
        "LocalAlloc" => Some(LocalAlloc as *const () as usize),
        "LocalReAlloc" => Some(LocalReAlloc as *const () as usize),
        "LocalFree" => Some(LocalFree as *const () as usize),
        "LocalLock" => Some(LocalLock as *const () as usize),
        "LocalUnlock" => Some(LocalUnlock as *const () as usize),
        "LocalSize" => Some(LocalSize as *const () as usize),
        "InitializeSListHead" => Some(InitializeSListHead as *const () as usize),
        "InterlockedFlushSList" => Some(InterlockedFlushSList as *const () as usize),
        "InterlockedPopEntrySList" => Some(InterlockedPopEntrySList as *const () as usize),
        "InterlockedPushEntrySList" => Some(InterlockedPushEntrySList as *const () as usize),
        "InterlockedPushListSListEx" => Some(InterlockedPushListSListEx as *const () as usize),
        "QueryDepthSList" => Some(QueryDepthSList as *const () as usize),
        "InterlockedIncrement" => Some(InterlockedIncrement as *const () as usize),
        "InterlockedDecrement" => Some(InterlockedDecrement as *const () as usize),
        "InterlockedExchange" => Some(InterlockedExchange as *const () as usize),
        "InterlockedExchangeAdd" => Some(InterlockedExchangeAdd as *const () as usize),
        "InterlockedCompareExchange" => Some(InterlockedCompareExchange as *const () as usize),
        "InterlockedIncrement64" => Some(InterlockedIncrement64 as *const () as usize),
        "InterlockedDecrement64" => Some(InterlockedDecrement64 as *const () as usize),
        "InterlockedExchange64" => Some(InterlockedExchange64 as *const () as usize),
        "InterlockedExchangeAdd64" => Some(InterlockedExchangeAdd64 as *const () as usize),
        "InterlockedCompareExchange64" => Some(InterlockedCompareExchange64 as *const () as usize),
        "InterlockedExchangePointer" => Some(InterlockedExchangePointer as *const () as usize),
        "InterlockedCompareExchangePointer" => {
            Some(InterlockedCompareExchangePointer as *const () as usize)
        }
        _ => None,
    }
}

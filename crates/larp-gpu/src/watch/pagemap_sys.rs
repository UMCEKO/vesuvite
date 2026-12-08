use super::PAGE;

const UFFD_USER_MODE_ONLY: libc::c_int = 1;
const UFFD_API: u64 = 0xAA;
const UFFD_FEATURE_WP_HUGETLBFS_SHMEM: u64 = 1 << 12;
const UFFD_FEATURE_WP_ASYNC: u64 = 1 << 15;
const UFFDIO_API: libc::c_ulong = 0xC018_AA3F;
const UFFDIO_REGISTER: libc::c_ulong = 0xC020_AA00;
const UFFDIO_WRITEPROTECT: libc::c_ulong = 0xC018_AA06;
const UFFDIO_REGISTER_MODE_WP: u64 = 1 << 1;
const UFFDIO_WRITEPROTECT_MODE_WP: u64 = 1 << 0;
const UFFDIO_BIT_WRITEPROTECT: u64 = 1 << 6;
const PAGEMAP_SCAN: libc::c_ulong = 0xC060_6610;
const PAGE_IS_WPALLOWED: u64 = 1 << 0;
const PAGE_IS_WRITTEN: u64 = 1 << 1;
const PM_SCAN_WP_MATCHING: u64 = 1 << 0;
const PM_SCAN_CHECK_WPASYNC: u64 = 1 << 1;
const SCAN_VEC_LEN: usize = 256;
const KERNEL_PAGE: usize = 4096;

#[repr(C)]
struct UffdioApi {
    api: u64,
    features: u64,
    ioctls: u64,
}

#[repr(C)]
struct UffdioRange {
    start: u64,
    len: u64,
}

#[repr(C)]
struct UffdioRegister {
    range: UffdioRange,
    mode: u64,
    ioctls: u64,
}

#[repr(C)]
struct UffdioWriteprotect {
    range: UffdioRange,
    mode: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PageRegion {
    start: u64,
    end: u64,
    categories: u64,
}

#[repr(C)]
struct PmScanArg {
    size: u64,
    flags: u64,
    start: u64,
    end: u64,
    walk_end: u64,
    vec: u64,
    vec_len: u64,
    max_pages: u64,
    category_inverted: u64,
    category_mask: u64,
    category_anyof_mask: u64,
    return_mask: u64,
}

const _: () = assert!(std::mem::size_of::<UffdioApi>() == 24);
const _: () = assert!(std::mem::size_of::<UffdioRange>() == 16);
const _: () = assert!(std::mem::size_of::<UffdioRegister>() == 32);
const _: () = assert!(std::mem::size_of::<UffdioWriteprotect>() == 24);
const _: () = assert!(std::mem::size_of::<PageRegion>() == 24);
const _: () = assert!(std::mem::size_of::<PmScanArg>() == 96);

struct OwnedFd(libc::c_int);

impl OwnedFd {
    fn into_raw(self) -> libc::c_int {
        let fd = self.0;
        std::mem::forget(self);
        fd
    }
}

impl Drop for OwnedFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            unsafe {
                libc::close(self.0);
            }
        }
    }
}

struct ProbeMapping {
    ptr: *mut libc::c_void,
    len: usize,
}

impl Drop for ProbeMapping {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr, self.len);
        }
    }
}

pub(super) struct ProbedFds {
    pub(super) uffd: libc::c_int,
    pub(super) pagemap_fd: libc::c_int,
    #[cfg(test)]
    pub(super) has_shmem: bool,
}

pub(super) fn pagemap_env_enabled(val: Option<&str>) -> bool {
    let Some(v) = val.map(str::trim) else {
        return true;
    };
    !(v == "0"
        || v.eq_ignore_ascii_case("false")
        || v.eq_ignore_ascii_case("no")
        || v.eq_ignore_ascii_case("off"))
}

fn last_errno() -> libc::c_int {
    unsafe { *libc::__errno_location() }
}

unsafe fn sys_ioctl<T>(fd: libc::c_int, req: libc::c_ulong, arg: &mut T) -> Result<libc::c_long, libc::c_int> {
    loop {
        let rc = unsafe { libc::syscall(libc::SYS_ioctl, fd as libc::c_long, req, arg as *mut T) };
        if rc >= 0 {
            return Ok(rc);
        }
        let err = last_errno();
        if err != libc::EINTR {
            return Err(err);
        }
    }
}

fn open_userfaultfd() -> Result<OwnedFd, libc::c_int> {
    let base_flags = libc::O_CLOEXEC | libc::O_NONBLOCK;
    let rc = unsafe { libc::syscall(libc::SYS_userfaultfd, (base_flags | UFFD_USER_MODE_ONLY) as libc::c_long) };
    if rc >= 0 {
        return Ok(OwnedFd(rc as libc::c_int));
    }
    let err = last_errno();
    if err == libc::EINVAL {
        let rc2 = unsafe { libc::syscall(libc::SYS_userfaultfd, base_flags as libc::c_long) };
        if rc2 >= 0 {
            return Ok(OwnedFd(rc2 as libc::c_int));
        }
        return Err(last_errno());
    }
    Err(err)
}

fn open_pagemap_fd() -> Result<OwnedFd, libc::c_int> {
    loop {
        let fd = unsafe { libc::open(c"/proc/self/pagemap".as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if fd >= 0 {
            return Ok(OwnedFd(fd));
        }
        let err = last_errno();
        if err != libc::EINTR {
            return Err(err);
        }
    }
}

pub(super) fn raw_register_wp(uffd: libc::c_int, start: usize, len: usize) -> Result<u64, libc::c_int> {
    let mut reg = UffdioRegister {
        range: UffdioRange { start: start as u64, len: len as u64 },
        mode: UFFDIO_REGISTER_MODE_WP,
        ioctls: 0,
    };
    unsafe { sys_ioctl(uffd, UFFDIO_REGISTER, &mut reg) }?;
    Ok(reg.ioctls)
}

pub(super) fn raw_writeprotect(uffd: libc::c_int, start: usize, len: usize, arm: bool) -> Result<(), libc::c_int> {
    let mut wp = UffdioWriteprotect {
        range: UffdioRange { start: start as u64, len: len as u64 },
        mode: if arm { UFFDIO_WRITEPROTECT_MODE_WP } else { 0 },
    };
    unsafe { sys_ioctl(uffd, UFFDIO_WRITEPROTECT, &mut wp) }?;
    Ok(())
}

pub(super) fn raw_pagemap_scan(
    pagemap_fd: libc::c_int,
    start_addr: usize,
    end_addr: usize,
    out_blocks: &mut Vec<usize>,
) -> Result<(), libc::c_int> {
    let mut vec = [PageRegion { start: 0, end: 0, categories: 0 }; SCAN_VEC_LEN];
    let mut cursor = start_addr;
    let mut last_pushed = usize::MAX;
    while cursor < end_addr {
        let mut arg = PmScanArg {
            size: std::mem::size_of::<PmScanArg>() as u64,
            flags: PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC,
            start: cursor as u64,
            end: end_addr as u64,
            walk_end: 0,
            vec: vec.as_mut_ptr() as u64,
            vec_len: vec.len() as u64,
            max_pages: 0,
            category_inverted: 0,
            category_mask: PAGE_IS_WRITTEN | PAGE_IS_WPALLOWED,
            category_anyof_mask: 0,
            return_mask: PAGE_IS_WRITTEN,
        };
        let count = unsafe { sys_ioctl(pagemap_fd, PAGEMAP_SCAN, &mut arg) }? as usize;
        for reg in &vec[..count.min(vec.len())] {
            let s = (reg.start as usize).max(start_addr);
            let e = (reg.end as usize).min(end_addr);
            if s >= e {
                continue;
            }
            for page in s / PAGE..e.div_ceil(PAGE) {
                if page != last_pushed {
                    last_pushed = page;
                    out_blocks.push(page);
                }
            }
        }
        let next = arg.walk_end as usize;
        if next >= end_addr || next <= cursor {
            break;
        }
        cursor = next;
    }
    Ok(())
}

pub(super) fn probe_fds() -> Option<ProbedFds> {
    let env_val = std::env::var("LARP_WATCH_PAGEMAP").ok();
    if !pagemap_env_enabled(env_val.as_deref()) {
        tracing::info!("watch: PAGEMAP_SCAN disabled via LARP_WATCH_PAGEMAP, using mprotect guards");
        return None;
    }
    let uffd = match open_userfaultfd() {
        Ok(fd) => fd,
        Err(errno) => {
            tracing::info!(errno, "watch: userfaultfd unavailable, falling back to mprotect guards");
            return None;
        }
    };
    let mut api = UffdioApi {
        api: UFFD_API,
        features: UFFD_FEATURE_WP_ASYNC,
        ioctls: 0,
    };
    if let Err(errno) = unsafe { sys_ioctl(uffd.0, UFFDIO_API, &mut api) } {
        tracing::info!(errno, "watch: UFFDIO_API WP_ASYNC handshake failed, falling back to mprotect guards");
        return None;
    }
    if (api.features & UFFD_FEATURE_WP_ASYNC) == 0 {
        tracing::info!(features = api.features, "watch: UFFD_FEATURE_WP_ASYNC not advertised, falling back to mprotect guards");
        return None;
    }
    let has_shmem = (api.features & UFFD_FEATURE_WP_HUGETLBFS_SHMEM) != 0;
    let pagemap_fd = match open_pagemap_fd() {
        Ok(fd) => fd,
        Err(errno) => {
            tracing::warn!(errno, "watch: /proc/self/pagemap open failed, falling back to mprotect guards");
            return None;
        }
    };
    let probe_ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            KERNEL_PAGE,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if probe_ptr == libc::MAP_FAILED {
        tracing::warn!(errno = last_errno(), "watch: pagemap probe mmap failed, falling back to mprotect guards");
        return None;
    }
    let _probe_map = ProbeMapping { ptr: probe_ptr, len: KERNEL_PAGE };
    let probe_addr = probe_ptr as usize;
    let ioctls = match raw_register_wp(uffd.0, probe_addr, KERNEL_PAGE) {
        Ok(bits) => bits,
        Err(errno) => {
            tracing::info!(errno, "watch: UFFDIO_REGISTER WP probe failed, falling back to mprotect guards");
            return None;
        }
    };
    if (ioctls & UFFDIO_BIT_WRITEPROTECT) == 0 {
        tracing::info!(ioctls, "watch: UFFDIO_WRITEPROTECT unavailable, falling back to mprotect guards");
        return None;
    }
    let mut hits = Vec::new();
    if let Err(errno) = raw_pagemap_scan(pagemap_fd.0, probe_addr, probe_addr + KERNEL_PAGE, &mut hits) {
        tracing::info!(errno, "watch: PAGEMAP_SCAN initial probe failed, falling back to mprotect guards");
        return None;
    }
    unsafe {
        std::ptr::write_volatile(probe_ptr.cast::<u8>(), 0x5A);
    }
    hits.clear();
    if let Err(errno) = raw_pagemap_scan(pagemap_fd.0, probe_addr, probe_addr + KERNEL_PAGE, &mut hits) {
        tracing::warn!(errno, "watch: PAGEMAP_SCAN write probe failed, falling back to mprotect guards");
        return None;
    }
    if hits.is_empty() {
        tracing::warn!("watch: PAGEMAP_SCAN write probe missed write, falling back to mprotect guards");
        return None;
    }
    hits.clear();
    if let Err(errno) = raw_pagemap_scan(pagemap_fd.0, probe_addr, probe_addr + KERNEL_PAGE, &mut hits) {
        tracing::warn!(errno, "watch: PAGEMAP_SCAN re-arm probe failed, falling back to mprotect guards");
        return None;
    }
    if !hits.is_empty() {
        tracing::warn!("watch: PAGEMAP_SCAN failed to re-arm WP bit, falling back to mprotect guards");
        return None;
    }
    tracing::info!(shmem = has_shmem, "watch: enabled PAGEMAP_SCAN + UFFD_FEATURE_WP_ASYNC write-watch");
    Some(ProbedFds {
        uffd: uffd.into_raw(),
        pagemap_fd: pagemap_fd.into_raw(),
        #[cfg(test)]
        has_shmem,
    })
}

#[inline]
pub(super) fn runs_covers(runs: &[(usize, usize)], first: usize, last: usize) -> bool {
    if first >= last {
        return true;
    }
    let i = runs.partition_point(|&(a, _)| a <= first);
    i > 0 && last <= runs[i - 1].1
}

#[inline]
pub(super) fn runs_contains(runs: &[(usize, usize)], block: usize) -> bool {
    runs_covers(runs, block, block.saturating_add(1))
}

pub(super) fn runs_insert(runs: &mut Vec<(usize, usize)>, mut first: usize, mut last: usize) {
    if first >= last {
        return;
    }
    let lo = runs.partition_point(|&(_, b)| b < first);
    let mut hi = lo;
    while hi < runs.len() && runs[hi].0 <= last {
        first = first.min(runs[hi].0);
        last = last.max(runs[hi].1);
        hi += 1;
    }
    if lo == hi {
        runs.insert(lo, (first, last));
    } else {
        runs[lo] = (first, last);
        if hi > lo + 1 {
            runs.drain(lo + 1..hi);
        }
    }
}

pub(super) fn runs_remove(runs: &mut Vec<(usize, usize)>, first: usize, last: usize) -> Vec<(usize, usize)> {
    let mut removed = Vec::new();
    if first >= last || runs.is_empty() {
        return removed;
    }
    let lo = runs.partition_point(|&(_, b)| b <= first);
    if lo >= runs.len() || runs[lo].0 >= last {
        return removed;
    }
    let mut hi = lo;
    while hi < runs.len() && runs[hi].0 < last {
        hi += 1;
    }
    let mut replacement = Vec::new();
    for &(a, b) in &runs[lo..hi] {
        let cut_a = a.max(first);
        let cut_b = b.min(last);
        if cut_a < cut_b {
            removed.push((cut_a, cut_b));
        }
        if a < first {
            replacement.push((a, first));
        }
        if b > last {
            replacement.push((last, b));
        }
    }
    runs.splice(lo..hi, replacement);
    removed
}

pub(super) fn runs_missing(runs: &[(usize, usize)], first: usize, last: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if first >= last {
        return out;
    }
    let mut cursor = first;
    let mut i = runs.partition_point(|&(_, b)| b <= first);
    while i < runs.len() && runs[i].0 < last {
        let (a, b) = runs[i];
        if a > cursor {
            out.push((cursor, a.min(last)));
        }
        cursor = cursor.max(b);
        if cursor >= last {
            return out;
        }
        i += 1;
    }
    if cursor < last {
        out.push((cursor, last));
    }
    out
}

pub(super) fn runs_intersect(runs: &[(usize, usize)], first: usize, last: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if first >= last {
        return out;
    }
    let mut i = runs.partition_point(|&(_, b)| b <= first);
    while i < runs.len() && runs[i].0 < last {
        let a = runs[i].0.max(first);
        let b = runs[i].1.min(last);
        if a < b {
            out.push((a, b));
        }
        i += 1;
    }
    out
}

pub(super) fn merge_blocks_to_runs(blocks: &mut Vec<usize>) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if blocks.is_empty() {
        return out;
    }
    blocks.sort_unstable();
    blocks.dedup();
    let mut start = blocks[0];
    let mut end = start + 1;
    for &b in &blocks[1..] {
        if b == end {
            end += 1;
        } else {
            out.push((start, end));
            start = b;
            end = b + 1;
        }
    }
    out.push((start, end));
    out
}

#[allow(unused_imports)]
use super::*;

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LinuxRegion {
    Mapped { end: usize, read: bool, write: bool },
    Unmapped { next_start: Option<usize> },
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[allow(dead_code)]
pub(super) struct ProcmapQuery {
    pub(super) size: u64,
    pub(super) query_flags: u64,
    pub(super) query_addr: u64,
    pub(super) vma_start: u64,
    pub(super) vma_end: u64,
    pub(super) vma_flags: u64,
    pub(super) vma_page_size: u64,
    pub(super) vma_offset: u64,
    pub(super) inode: u64,
    pub(super) dev_major: u32,
    pub(super) dev_minor: u32,
    pub(super) vma_name_size: u32,
    pub(super) build_id_size: u32,
    pub(super) vma_name_addr: u64,
    pub(super) build_id_addr: u64,
}

#[cfg(target_os = "linux")]
pub(super) const PROCMAP_QUERY: libc::c_ulong = 0xC068_6611;
#[cfg(target_os = "linux")]
const _: () = assert!(std::mem::size_of::<ProcmapQuery>() == 104);
#[cfg(target_os = "linux")]
pub(super) const PROCMAP_QUERY_VMA_READABLE: u64 = 0x01;
#[cfg(target_os = "linux")]
pub(super) const PROCMAP_QUERY_VMA_WRITABLE: u64 = 0x02;
#[cfg(target_os = "linux")]
pub(super) const PROCMAP_QUERY_COVERING_OR_NEXT_VMA: u64 = 0x10;

#[cfg(target_os = "linux")]
pub(super) struct ErrnoGuard(pub(super) libc::c_int);

#[cfg(target_os = "linux")]
impl ErrnoGuard {
    pub(super) fn save() -> Self {
        Self(unsafe { *libc::__errno_location() })
    }
}

#[cfg(target_os = "linux")]
impl Drop for ErrnoGuard {
    fn drop(&mut self) {
        unsafe {
            *libc::__errno_location() = self.0;
        }
    }
}

#[cfg(target_os = "linux")]
pub(super) fn proc_maps_fd() -> libc::c_int {
    static MAPS_FD: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);
    let fd = MAPS_FD.load(Ordering::Acquire);
    if fd >= 0 {
        return fd;
    }
    let opened = loop {
        let r = unsafe { libc::open(c"/proc/self/maps".as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if r >= 0 {
            break r;
        }
        if unsafe { *libc::__errno_location() } != libc::EINTR {
            return -1;
        }
    };
    match MAPS_FD.compare_exchange(-1, opened, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => opened,
        Err(existing) => {
            unsafe {
                libc::close(opened);
            }
            existing
        }
    }
}

#[cfg(target_os = "linux")]
pub(super) fn linux_region(at: usize) -> Option<LinuxRegion> {
    static PROCMAP_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let _errno = ErrnoGuard::save();
    let state = PROCMAP_STATE.load(Ordering::Relaxed);
    if state != 2 {
        let fd = proc_maps_fd();
        if fd >= 0 {
            let mut q = ProcmapQuery {
                size: std::mem::size_of::<ProcmapQuery>() as u64,
                query_flags: PROCMAP_QUERY_COVERING_OR_NEXT_VMA,
                query_addr: at as u64,
                vma_start: 0,
                vma_end: 0,
                vma_flags: 0,
                vma_page_size: 0,
                vma_offset: 0,
                inode: 0,
                dev_major: 0,
                dev_minor: 0,
                vma_name_size: 0,
                build_id_size: 0,
                vma_name_addr: 0,
                build_id_addr: 0,
            };
            let rc = loop {
                let r = unsafe {
                    libc::syscall(
                        libc::SYS_ioctl,
                        fd as libc::c_long,
                        PROCMAP_QUERY,
                        &mut q as *mut ProcmapQuery,
                    )
                };
                if r == 0 || unsafe { *libc::__errno_location() } != libc::EINTR {
                    break r;
                }
            };
            if rc == 0 {
                if state == 0 {
                    PROCMAP_STATE.store(1, Ordering::Relaxed);
                }
                let start = q.vma_start as usize;
                let end = q.vma_end as usize;
                if (start..end).contains(&at) {
                    return Some(LinuxRegion::Mapped {
                        end,
                        read: (q.vma_flags & PROCMAP_QUERY_VMA_READABLE) != 0,
                        write: (q.vma_flags & PROCMAP_QUERY_VMA_WRITABLE) != 0,
                    });
                }
                return Some(LinuxRegion::Unmapped { next_start: Some(start) });
            }
            let err = unsafe { *libc::__errno_location() };
            if err == libc::ENOENT {
                if state == 0 {
                    PROCMAP_STATE.store(1, Ordering::Relaxed);
                }
                return Some(LinuxRegion::Unmapped { next_start: None });
            }
            if matches!(err, libc::ENOTTY | libc::EINVAL | libc::ENOSYS | libc::EOPNOTSUPP) {
                PROCMAP_STATE.store(2, Ordering::Relaxed);
            }
        }
    }
    linux_region_stream(at)
}

#[cfg(target_os = "linux")]
pub(super) fn parse_hex_usize(bytes: &[u8]) -> Option<usize> {
    if bytes.is_empty() {
        return None;
    }
    let mut val = 0usize;
    for &b in bytes {
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as usize,
            b'a'..=b'f' => (b - b'a' + 10) as usize,
            b'A'..=b'F' => (b - b'A' + 10) as usize,
            _ => return None,
        };
        val = val.checked_mul(16)?.checked_add(digit)?;
    }
    Some(val)
}

#[cfg(target_os = "linux")]
pub(super) fn parse_maps_line(line: &[u8]) -> Option<(usize, usize, bool, bool)> {
    let dash = line.iter().position(|&b| b == b'-')?;
    let start = parse_hex_usize(&line[..dash])?;
    let rest = &line[dash + 1..];
    let space = rest.iter().position(|&b| b == b' ')?;
    let end = parse_hex_usize(&rest[..space])?;
    let perms = &rest[space + 1..];
    if perms.len() < 2 {
        return None;
    }
    Some((start, end, perms[0] == b'r', perms[1] == b'w'))
}

#[cfg(target_os = "linux")]
#[inline(never)]
pub(super) fn linux_region_stream(at: usize) -> Option<LinuxRegion> {
    // Fallback for Linux < 6.11 without PROCMAP_QUERY: stack-only async-signal-safe scan.
    let fd = loop {
        let r = unsafe { libc::open(c"/proc/self/maps".as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if r >= 0 {
            break r;
        }
        if unsafe { *libc::__errno_location() } != libc::EINTR {
            return None;
        }
    };
    struct FdGuard(libc::c_int);
    impl Drop for FdGuard {
        fn drop(&mut self) {
            unsafe {
                libc::close(self.0);
            }
        }
    }
    let _fd_guard = FdGuard(fd);
    let mut chunk = [0u8; 4096];
    let mut line = [0u8; 64];
    let mut line_len = 0usize;
    let mut skip_to_eol = false;
    loop {
        let n = unsafe { libc::read(fd, chunk.as_mut_ptr().cast(), chunk.len()) };
        if n < 0 {
            if unsafe { *libc::__errno_location() } == libc::EINTR {
                continue;
            }
            return None;
        }
        if n == 0 {
            if !skip_to_eol
                && line_len > 0
                && let Some((start, end, read, write)) = parse_maps_line(&line[..line_len])
            {
                if (start..end).contains(&at) {
                    return Some(LinuxRegion::Mapped { end, read, write });
                }
                if start > at {
                    return Some(LinuxRegion::Unmapped { next_start: Some(start) });
                }
            }
            return Some(LinuxRegion::Unmapped { next_start: None });
        }
        let bytes = &chunk[..n as usize];
        let mut pos = 0usize;
        while pos < bytes.len() {
            if skip_to_eol {
                if let Some(nl) = bytes[pos..].iter().position(|&b| b == b'\n') {
                    pos += nl + 1;
                    skip_to_eol = false;
                    line_len = 0;
                } else {
                    break;
                }
                continue;
            }
            let rest = &bytes[pos..];
            let nl = rest.iter().position(|&b| b == b'\n');
            let seg_len = nl.unwrap_or(rest.len());
            let take = seg_len.min(line.len() - line_len);
            line[line_len..line_len + take].copy_from_slice(&rest[..take]);
            line_len += take;
            let line_done = nl.is_some() || line_len == line.len();
            if let Some(nl_off) = nl {
                pos += nl_off + 1;
            } else {
                pos = bytes.len();
            }
            if line_done {
                if let Some((start, end, read, write)) = parse_maps_line(&line[..line_len]) {
                    if (start..end).contains(&at) {
                        return Some(LinuxRegion::Mapped { end, read, write });
                    }
                    if start > at {
                        return Some(LinuxRegion::Unmapped { next_start: Some(start) });
                    }
                }
                line_len = 0;
                if nl.is_none() {
                    skip_to_eol = true;
                }
            }
        }
    }
}

//! Cross-platform OS shims for larp-gpu (Windows Win32 vs native Linux).

#[cfg(target_os = "linux")]
pub mod imp {
    use std::ffi::c_void;

    pub fn user_space_bounds() -> (usize, usize) {
        (0x1_0000, 0x0000_7fff_ffff_0000)
    }

    pub fn set_event(handle: usize) -> bool {
        if let Some(entry) = larp_win32_linux::handles::get_wait(handle) {
            return larp_win32_linux::handles::set_event_entry(&entry);
        }
        false
    }

    pub fn qpc_now() -> i64 {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        (ts.tv_sec as i64) * 10_000_000 + (ts.tv_nsec as i64) / 100
    }

    pub fn qpc_freq() -> i64 {
        10_000_000
    }

    pub fn current_tid() -> u32 {
        unsafe { libc::syscall(libc::SYS_gettid) as u32 }
    }

    pub fn thread_name(tid: u32) -> Option<String> {
        let s = std::fs::read_to_string(format!("/proc/self/task/{tid}/comm")).ok()?;
        let trimmed = s.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        }
    }

    pub fn set_below_normal_priority() {
        unsafe {
            libc::setpriority(libc::PRIO_PROCESS, 0, 5);
        }
    }

    pub unsafe fn commit(addr: *mut c_void, size: usize) -> bool {
        let page = (addr as usize) & !0xFFF;
        let end = (addr as usize + size + 0xFFF) & !0xFFF;
        unsafe { libc::mprotect(page as *mut c_void, end - page, libc::PROT_READ | libc::PROT_WRITE) == 0 }
    }

    pub unsafe fn decommit(addr: *mut c_void, size: usize) -> bool {
        let page = (addr as usize) & !0xFFF;
        let end = (addr as usize + size + 0xFFF) & !0xFFF;
        let len = end - page;
        unsafe {
            libc::madvise(page as *mut c_void, len, libc::MADV_DONTNEED);
            libc::mprotect(page as *mut c_void, len, libc::PROT_NONE) == 0
        }
    }

    pub unsafe fn discard(addr: *mut c_void, size: usize) {
        let page = (addr as usize) & !0xFFF;
        let end = (addr as usize + size + 0xFFF) & !0xFFF;
        unsafe {
            libc::madvise(page as *mut c_void, end - page, libc::MADV_DONTNEED);
        }
    }

    pub unsafe fn protect(addr: *mut c_void, size: usize, prot: libc::c_int) -> bool {
        let page = (addr as usize) & !0xFFF;
        let end = (addr as usize + size + 0xFFF) & !0xFFF;
        unsafe { libc::mprotect(page as *mut c_void, end - page, prot) == 0 }
    }

    pub fn avail_ram_bytes() -> u64 {
        let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
            return 0;
        };
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                    return kb * 1024;
                }
            }
        }
        0
    }

    pub fn process_rss_bytes() -> u64 {
        let Ok(text) = std::fs::read_to_string("/proc/self/statm") else {
            return 0;
        };
        let pages = text
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        pages * 4096
    }

    pub fn capture_backtrace(skip: u32, out: &mut [*mut c_void]) -> usize {
        unsafe {
            larp_loader::linux::seh::rtl_capture_stack_back_trace(
                skip,
                out.len() as u32,
                out.as_mut_ptr(),
                std::ptr::null_mut(),
            ) as usize
        }
    }
}

#[cfg(target_os = "linux")]
pub use imp::*;

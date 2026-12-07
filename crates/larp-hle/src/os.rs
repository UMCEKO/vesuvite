#![allow(dead_code)]

pub mod fs {
    use std::fs::{File, Metadata, OpenOptions};
    use std::io;
    use std::path::Path;

    pub fn file_read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            file.seek_read(buf, offset)
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::FileExt;
            file.read_at(buf, offset)
        }
    }

    pub fn file_write_at(file: &File, buf: &[u8], offset: u64) -> io::Result<usize> {
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            file.seek_write(buf, offset)
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::FileExt;
            file.write_at(buf, offset)
        }
    }

    pub fn file_meta_size_and_mtime_100ns(meta: &Metadata) -> (u64, u64) {
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            (meta.file_size(), meta.last_write_time())
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::MetadataExt;
            const WINDOWS_TICK_EPOCH_SECS: i64 = 11_644_473_600;
            let secs = meta.mtime().saturating_add(WINDOWS_TICK_EPOCH_SECS).max(0) as u64;
            let nsec = meta.mtime_nsec().max(0) as u64;
            let mtime = secs.saturating_mul(10_000_000).saturating_add(nsec / 100);
            (meta.len(), mtime)
        }
    }

    pub fn open_shared(opts: &mut OpenOptions, read: bool, write: bool) {
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, FILE_SHARE_WRITE};
            let mut mode = 0u32;
            if read {
                mode |= FILE_SHARE_READ;
            }
            if write {
                mode |= FILE_SHARE_WRITE;
            }
            opts.share_mode(mode);
        }
        #[cfg(target_os = "linux")]
        {
            let _ = (opts, read, write);
        }
    }

    pub fn disk_free_bytes(dir: &Path) -> u64 {
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
            let mut free = 0u64;
            let null = std::ptr::null_mut();
            let ok = unsafe {
                windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
                    wide.as_ptr(),
                    &mut free,
                    null,
                    null,
                )
            };
            if ok != 0 { free } else { u64::MAX }
        }
        #[cfg(target_os = "linux")]
        {
            let Ok(cpath) = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes()) else {
                return u64::MAX;
            };
            let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
            if unsafe { libc::statvfs(cpath.as_ptr(), &mut st) } == 0 {
                (st.f_bavail as u64).saturating_mul(st.f_frsize as u64)
            } else {
                u64::MAX
            }
        }
    }

    pub fn path_to_utf16(path: &Path) -> Vec<u16> {
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            path.as_os_str().encode_wide().collect()
        }
        #[cfg(target_os = "linux")]
        {
            path.to_string_lossy().encode_utf16().collect()
        }
    }

    pub fn ansi_to_utf16(bytes: &[u8]) -> Vec<u16> {
        #[cfg(windows)]
        {
            use windows_sys::Win32::Globalization::{CP_ACP, MultiByteToWideChar};
            if bytes.is_empty() {
                return Vec::new();
            }
            let len = unsafe {
                MultiByteToWideChar(
                    CP_ACP,
                    0,
                    bytes.as_ptr(),
                    bytes.len() as i32,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if len <= 0 {
                return bytes.iter().map(|&b| u16::from(b)).collect();
            }
            let mut out = vec![0u16; len as usize];
            unsafe {
                MultiByteToWideChar(
                    CP_ACP,
                    0,
                    bytes.as_ptr(),
                    bytes.len() as i32,
                    out.as_mut_ptr(),
                    len,
                );
            }
            out
        }
        #[cfg(target_os = "linux")]
        {
            match std::str::from_utf8(bytes) {
                Ok(s) => s.encode_utf16().collect(),
                Err(_) => bytes.iter().map(|&b| u16::from(b)).collect(),
            }
        }
    }

    pub fn logical_drives_mask() -> u32 {
        #[cfg(windows)]
        {
            unsafe { windows_sys::Win32::Storage::FileSystem::GetLogicalDrives() }
        }
        #[cfg(target_os = "linux")]
        {
            0
        }
    }
}

pub mod mem {
    use std::ffi::c_void;

    pub unsafe fn virtual_protect(
        addr: *const c_void,
        size: usize,
        protect: u32,
        old: *mut u32,
    ) -> bool {
        #[cfg(windows)]
        {
            unsafe {
                windows_sys::Win32::System::Memory::VirtualProtect(addr, size, protect, old) != 0
            }
        }
        #[cfg(target_os = "linux")]
        {
            let f = crate::modules::files::host!(
                "kernel32.dll",
                "VirtualProtect": unsafe extern "win64" fn(*const c_void, usize, u32, *mut u32) -> i32
            );
            unsafe { f(addr, size, protect, old) != 0 }
        }
    }

    pub unsafe fn virtual_alloc(
        addr: *const c_void,
        size: usize,
        alloc_type: u32,
        protect: u32,
    ) -> *mut c_void {
        #[cfg(windows)]
        {
            unsafe {
                windows_sys::Win32::System::Memory::VirtualAlloc(addr, size, alloc_type, protect)
            }
        }
        #[cfg(target_os = "linux")]
        {
            let f = crate::modules::files::host!(
                "kernel32.dll",
                "VirtualAlloc": unsafe extern "win64" fn(*const c_void, usize, u32, u32) -> *mut c_void
            );
            unsafe { f(addr, size, alloc_type, protect) }
        }
    }

    pub unsafe fn virtual_free(addr: *mut c_void, size: usize, free_type: u32) -> bool {
        #[cfg(windows)]
        {
            unsafe { windows_sys::Win32::System::Memory::VirtualFree(addr, size, free_type) != 0 }
        }
        #[cfg(target_os = "linux")]
        {
            let f = crate::modules::files::host!(
                "kernel32.dll",
                "VirtualFree": unsafe extern "win64" fn(*mut c_void, usize, u32) -> i32
            );
            unsafe { f(addr, size, free_type) != 0 }
        }
    }

    pub fn process_commit_bytes() -> usize {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::ProcessStatus::{
                K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let mut counters = PROCESS_MEMORY_COUNTERS {
                cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
                ..Default::default()
            };
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
            counters.PagefileUsage
        }
        #[cfg(target_os = "linux")]
        {
            let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
            std::fs::read_to_string("/proc/self/statm")
                .ok()
                .and_then(|s| s.split_whitespace().nth(1)?.parse::<usize>().ok())
                .map_or(0, |pages| pages.saturating_mul(page_size))
        }
    }
}

pub mod sys {
    use std::ffi::c_void;
    use std::time::Instant;

    pub fn sleep_ms(ms: u32) {
        #[cfg(windows)]
        {
            unsafe { windows_sys::Win32::System::Threading::Sleep(ms) };
        }
        #[cfg(target_os = "linux")]
        {
            if ms == 0 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(std::time::Duration::from_millis(u64::from(ms)));
            }
        }
    }

    pub fn current_tid() -> u32 {
        #[cfg(windows)]
        {
            unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
        }
        #[cfg(target_os = "linux")]
        {
            unsafe { libc::syscall(libc::SYS_gettid) as u32 }
        }
    }

    pub fn set_current_thread_priority(win_prio: i32) {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
            unsafe { SetThreadPriority(GetCurrentThread(), win_prio) };
        }
        #[cfg(target_os = "linux")]
        {
            let nice = match win_prio {
                p if p >= 15 => -15,
                2..=14 => -10,
                1 => -5,
                0 => 0,
                -1 => 5,
                -2 => 10,
                _ => 15,
            };
            unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, nice) };
        }
    }

    pub fn terminate_current_process(code: u32) -> ! {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
            unsafe { TerminateProcess(GetCurrentProcess(), code) };
            unreachable!("the process has ended")
        }
        #[cfg(target_os = "linux")]
        {
            unsafe { libc::_exit(code as i32) }
        }
    }

    pub fn get_last_error() -> u32 {
        #[cfg(windows)]
        {
            unsafe { windows_sys::Win32::Foundation::GetLastError() }
        }
        #[cfg(target_os = "linux")]
        {
            larp_loader::linux::teb::get_last_error()
        }
    }

    pub fn set_last_error(code: u32) {
        #[cfg(windows)]
        {
            unsafe { windows_sys::Win32::Foundation::SetLastError(code) };
        }
        #[cfg(target_os = "linux")]
        {
            larp_loader::linux::teb::set_last_error(code);
        }
    }

    pub fn create_event(manual_reset: bool, initial_state: bool) -> usize {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Threading::CreateEventW;
            unsafe {
                CreateEventW(
                    std::ptr::null(),
                    i32::from(manual_reset),
                    i32::from(initial_state),
                    std::ptr::null(),
                ) as usize
            }
        }
        #[cfg(target_os = "linux")]
        {
            let f = crate::modules::files::host!(
                "kernel32.dll",
                "CreateEventW": extern "win64" fn(*const c_void, i32, i32, *const u16) -> usize
            );
            f(
                std::ptr::null(),
                i32::from(manual_reset),
                i32::from(initial_state),
                std::ptr::null(),
            )
        }
    }

    pub fn set_event(handle: usize) -> bool {
        #[cfg(windows)]
        {
            unsafe { windows_sys::Win32::System::Threading::SetEvent(handle as *mut c_void) != 0 }
        }
        #[cfg(target_os = "linux")]
        {
            let f = crate::modules::files::host!(
                "kernel32.dll",
                "SetEvent": extern "win64" fn(usize) -> i32
            );
            f(handle) != 0
        }
    }

    pub fn close_handle(handle: usize) -> bool {
        #[cfg(windows)]
        {
            unsafe { windows_sys::Win32::Foundation::CloseHandle(handle as *mut c_void) != 0 }
        }
        #[cfg(target_os = "linux")]
        {
            larp_win32_linux::handles::close(handle)
        }
    }

    pub fn capture_backtrace(skip: u32, out: &mut [*mut c_void]) -> usize {
        if out.is_empty() {
            return 0;
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
            let n = unsafe {
                RtlCaptureStackBackTrace(
                    skip,
                    out.len() as u32,
                    out.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            usize::from(n)
        }
        #[cfg(target_os = "linux")]
        {
            let n = unsafe {
                larp_loader::linux::seh::rtl_capture_stack_back_trace(
                    skip,
                    out.len() as u32,
                    out.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            usize::from(n)
        }
    }

    pub fn process_start_instant() -> Instant {
        #[cfg(windows)]
        {
            use std::time::{Duration, SystemTime, UNIX_EPOCH};
            use windows_sys::Win32::Foundation::FILETIME;
            use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
            let zero = FILETIME {
                dwLowDateTime: 0,
                dwHighDateTime: 0,
            };
            let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
            let ok = unsafe {
                GetProcessTimes(
                    GetCurrentProcess(),
                    &mut created,
                    &mut exited,
                    &mut kernel,
                    &mut user,
                )
            };
            let now = Instant::now();
            if ok == 0 {
                return now;
            }
            let created =
                (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime);
            let created = Duration::from_nanos(created.saturating_mul(100));
            let since_1601 = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                + Duration::from_secs(11_644_473_600);
            since_1601
                .checked_sub(created)
                .and_then(|age| now.checked_sub(age))
                .unwrap_or(now)
        }
        #[cfg(target_os = "linux")]
        {
            static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
            *START.get_or_init(|| {
                let now = Instant::now();
                let ticks_per_sec = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as f64;
                let start_ticks = std::fs::read_to_string("/proc/self/stat")
                    .ok()
                    .and_then(|s| {
                        let rest = s.rsplit_once(')')?.1;
                        rest.split_whitespace().nth(19)?.parse::<u64>().ok()
                    });
                let uptime_secs = std::fs::read_to_string("/proc/uptime")
                    .ok()
                    .and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok());
                if let (Some(ticks), Some(uptime)) = (start_ticks, uptime_secs) {
                    let age_secs = (uptime - ticks as f64 / ticks_per_sec).max(0.0);
                    return now
                        .checked_sub(std::time::Duration::from_secs_f64(age_secs))
                        .unwrap_or(now);
                }
                now
            })
        }
    }
}

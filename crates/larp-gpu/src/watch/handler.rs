#[allow(unused_imports)]
use super::*;

/// [`title_memory_remapped`] and [`title_memory_view_again`]: the views
/// told of `[at, at + len)` are forgotten and its guards given up.
pub(super) fn unguarded(at: usize, len: usize) {
    // The views the runtime told us of there are no longer what it shows.
    crate::titleviews::views_gone(at, len);
    if len == 0 {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let range = first..last;
    // Other bytes now, with their own protection.
    #[cfg(feature = "diagnostics")]
    if crate::writers::observing() {
        OBSERVED.lock().unwrap_or_else(|e| e.into_inner()).retain(|block, _| !range.contains(block));
    }
    #[cfg(target_os = "linux")]
    if let Some(pm) = pagemap::backend() {
        pm.unguarded(first, last);
    }
    if !has_mprotect_guards() {
        return;
    }
    let mut g = guards();
    // Single-block fast path (common for `XMemMapPhysicalPagesScatter`
    // single-page remaps): zero `Vec` allocations under `GUARDS`.
    if first + 1 == last {
        g.absent.remove(&first);
        g.views.remove(&first);
        if !g.hot.is_empty() {
            g.hot.remove(&first);
        }
        if !g.guarded_at.is_empty() {
            g.guarded_at.remove(&first);
        }
        if g.protected.remove(&first) {
            g.clean.remove(&first);
            let _opened = release_aliases(&mut g, first);
            #[cfg(feature = "diagnostics")]
            crate::vmcalls::aliases_released(_opened);
        }
        if !g.alias.is_empty()
            && let Some(shown) = g.alias.remove(&first)
        {
            for block in shown {
                if let Some(set) = g.alias_of.get_mut(&block) {
                    set.remove(&first);
                    if set.is_empty() {
                        g.alias_of.remove(&block);
                    }
                }
            }
        }
        return;
    }
    if !g.absent.is_empty() {
        let absent: Vec<usize> = g.absent.range(range.clone()).copied().collect();
        for block in absent {
            g.absent.remove(&block);
        }
    }
    if !g.views.is_empty() {
        let views: Vec<usize> = g.views.range(range.clone()).copied().collect();
        for block in views {
            g.views.remove(&block);
        }
    }
    if !g.hot.is_empty() || !g.guarded_at.is_empty() {
        let gone: Vec<usize> = g.hot.range(range.clone()).map(|(&b, _)| b).collect();
        for block in gone {
            g.hot.remove(&block);
        }
        let gone: Vec<usize> = g.guarded_at.range(range.clone()).map(|(&b, _)| b).collect();
        for block in gone {
            g.guarded_at.remove(&block);
        }
    }
    if !g.protected.is_empty() {
        let blocks: Vec<usize> = g.protected.range(range.clone()).copied().collect();
        for block in blocks {
            g.protected.remove(&block);
            g.clean.remove(&block);
            // Its aliases elsewhere still show the old pages, read-only by us.
            let _opened = release_aliases(&mut g, block);
            #[cfg(feature = "diagnostics")]
            crate::vmcalls::aliases_released(_opened);
        }
    }
    // Aliases mapped anew here are read-write and show other bytes now.
    if !g.alias.is_empty() {
        let aliases: Vec<usize> = g.alias.range(range).map(|(&a, _)| a).collect();
        for a in aliases {
            for block in g.alias.remove(&a).unwrap_or_default() {
                if let Some(set) = g.alias_of.get_mut(&block) {
                    set.remove(&a);
                    if set.is_empty() {
                        g.alias_of.remove(&block);
                    }
                }
            }
        }
    }
}

/// Whether [`install`] has registered the write-fault vectored handler.
pub(super) static HANDLER_INSTALLED: AtomicBool = AtomicBool::new(false);

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
#[cfg(windows)]
pub(super) fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        let _noted = crate::stall::doing(crate::stall::Doing::Handler, at as u64);
        let mut g = guards();
        #[cfg(feature = "diagnostics")]
        let observed = unobserve(at, at + 1);
        if open(&mut g, at, at + 1) {
            faulted(&mut g, at / BLOCK);
            // The writer log takes the locks of the title's events: not
            // under the guards'.
            drop(g);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            #[cfg(feature = "diagnostics")]
            {
                *FAULTED.lock().unwrap_or_else(|e| e.into_inner()).entry(at / BLOCK).or_insert(0) += 1;
                crate::writers::fault(unsafe { (*info).ContextRecord }, at);
            }
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        #[cfg(feature = "diagnostics")]
        if observed {
            drop(g);
            crate::writers::fault(unsafe { (*info).ContextRecord }, at);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if writable(at) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
        HANDLER_INSTALLED.store(true, Ordering::Release);
    });
}

#[cfg(target_os = "linux")]
pub(super) fn install() {
    use larp_loader::linux::seh::ExceptionPointers;
    use larp_loader::linux::signal::{EXCEPTION_ACCESS_VIOLATION, add_vectored_exception_handler};
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    unsafe extern "win64" fn on_write(info: *mut ExceptionPointers) -> i32 {
        let r = unsafe { &*(*info).exception_record };
        const WRITE: usize = 1;
        if r.exception_code != EXCEPTION_ACCESS_VIOLATION
            || r.number_parameters < 2
            || r.exception_information[0] != WRITE
        {
            return CONTINUE_SEARCH;
        }
        let at = r.exception_information[1];
        let _noted = crate::stall::doing(crate::stall::Doing::Handler, at as u64);
        let mut g = guards();
        #[cfg(feature = "diagnostics")]
        let observed = unobserve(at, at + 1);
        if open(&mut g, at, at + 1) {
            faulted(&mut g, at / BLOCK);
            drop(g);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            #[cfg(feature = "diagnostics")]
            {
                *FAULTED.lock().unwrap_or_else(|e| e.into_inner()).entry(at / BLOCK).or_insert(0) += 1;
                crate::writers::fault(unsafe { (*info).context_record }, at);
            }
            return CONTINUE_EXECUTION;
        }
        #[cfg(feature = "diagnostics")]
        if observed {
            drop(g);
            crate::writers::fault(unsafe { (*info).context_record }, at);
            return CONTINUE_EXECUTION;
        }
        if writable(at) {
            CONTINUE_EXECUTION
        } else {
            CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = proc_maps_fd();
        add_vectored_exception_handler(1, on_write);
        HANDLER_INSTALLED.store(true, Ordering::Release);
    });
}

/// Diagnostics, with `crate::writers::observing`: blocks of write-watched
/// memory made read-only after a refresh took them, with the protection
/// they had, only so that the first write to each is a fault whose writer
/// can be named. Nothing a copy holds depends on them.
#[cfg(feature = "diagnostics")]
pub(super) static OBSERVED: Mutex<BTreeMap<usize, u32>> = Mutex::new(BTreeMap::new());

/// A refresh asked about title memory `[start, end)`: with
/// `crate::writers::observing`, its blocks that are not view memory (which
/// has its guards) are made read-only until their next write.
#[cfg(all(feature = "diagnostics", windows))]
pub(crate) fn observe(start: usize, end: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    if !crate::writers::observing() || start >= end {
        return;
    }
    let g = guards();
    let mut observed = OBSERVED.lock().unwrap_or_else(|e| e.into_inner());
    for block in start / BLOCK..end.div_ceil(BLOCK) {
        if g.protected.contains(&block) || g.absent.contains(&block) || g.views.contains(&block) || observed.contains_key(&block) {
            continue;
        }
        let mut old = 0;
        // SAFETY: title memory; only its protection changes.
        if unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } == 0 {
            continue;
        }
        if old == PAGE_READWRITE {
            observed.insert(block, old);
        } else {
            unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
        }
    }
}

#[cfg(all(feature = "diagnostics", target_os = "linux"))]
pub(crate) fn observe(_start: usize, _end: usize) {}

/// Gives the blocks of `[start, end)` made read-only by [`observe`] their
/// protection back; whether any was.
#[cfg(all(feature = "diagnostics", windows))]
pub(super) fn unobserve(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::VirtualProtect;
    if !crate::writers::observing() {
        return false;
    }
    let mut observed = OBSERVED.lock().unwrap_or_else(|e| e.into_inner());
    let blocks: Vec<(usize, u32)> = observed.range(start / BLOCK..end.div_ceil(BLOCK)).map(|(&b, &p)| (b, p)).collect();
    for &(block, protection) in &blocks {
        observed.remove(&block);
        let mut old = 0;
        // SAFETY: title memory; only its protection changes.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, protection, &mut old) };
    }
    !blocks.is_empty()
}

#[cfg(all(feature = "diagnostics", target_os = "linux"))]
pub(super) fn unobserve(_start: usize, _end: usize) -> bool {
    false
}

/// Diagnostics: guard faults taken per block since the start.
#[cfg(feature = "diagnostics")]
pub(super) static FAULTED: Mutex<std::collections::BTreeMap<usize, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// Whether `at` is committed memory that can be read now, or written with
/// `write` (read-only memory is another handler's: a guard's).
#[cfg(windows)]
pub(super) fn accessible(at: usize, write: bool) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READONLY, PAGE_READWRITE,
        VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    let can = match info.Protect {
        PAGE_READWRITE | PAGE_EXECUTE_READWRITE => true,
        PAGE_READONLY | PAGE_EXECUTE_READ => !write,
        _ => false,
    };
    n != 0 && info.State == MEM_COMMIT && can
}

#[cfg(target_os = "linux")]
pub(super) fn accessible(at: usize, write: bool) -> bool {
    matches!(
        linux_region(at),
        Some(LinuxRegion::Mapped { read, write: w, .. }) if if write { w } else { read }
    )
}

/// Whether `at` is committed read-write memory now.
#[cfg(windows)]
pub(super) fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

#[cfg(target_os = "linux")]
pub(super) fn writable(at: usize) -> bool {
    matches!(linux_region(at), Some(LinuxRegion::Mapped { write: true, .. }))
}

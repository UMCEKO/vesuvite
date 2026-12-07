#![cfg(target_os = "linux")]

use std::arch::asm;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use larp_loader::linux::seh::{
    ExceptionPointers, Win64Context, rtl_capture_context, rtl_capture_stack_back_trace,
};
use larp_loader::linux::signal::{
    EXCEPTION_ACCESS_VIOLATION, add_vectored_exception_handler, install_signal_handlers,
    remove_vectored_exception_handler,
};
use larp_loader::linux::teb::{
    TLS_MINIMUM_AVAILABLE, current_teb, get_last_error, init_thread_teb, set_last_error, tls_alloc,
    tls_free, tls_get_value, tls_set_value,
};
use larp_loader::linux::threads::spawn_win64_thread;

#[test]
fn teb_gs_and_tls_roundtrip() {
    let teb = init_thread_teb();
    assert!(!teb.is_null());
    assert_eq!(current_teb(), Some(teb));

    let gs_self: usize;
    let gs_tls: usize;
    unsafe {
        asm!(
            "mov {self_ptr}, gs:[0x30]",
            "mov {tls_ptr}, gs:[0x58]",
            self_ptr = out(reg) gs_self,
            tls_ptr = out(reg) gs_tls,
            options(nostack, readonly, preserves_flags),
        );
    }
    assert_eq!(gs_self, teb as usize);
    assert_ne!(gs_tls, 0);

    set_last_error(0xDEAD_BEEF);
    assert_eq!(get_last_error(), 0xDEAD_BEEF);
    let gs_last_err: u32;
    unsafe {
        asm!(
            "mov {err:e}, gs:[0x68]",
            err = out(reg) gs_last_err,
            options(nostack, readonly, preserves_flags),
        );
    }
    assert_eq!(gs_last_err, 0xDEAD_BEEF);

    let total = TLS_MINIMUM_AVAILABLE + 8;
    let mut slots = Vec::with_capacity(total);
    for _ in 0..total {
        let idx = tls_alloc();
        assert_ne!(idx, u32::MAX);
        slots.push(idx);
    }
    assert!(slots.iter().any(|&i| (i as usize) < TLS_MINIMUM_AVAILABLE));
    assert!(slots.iter().any(|&i| (i as usize) >= TLS_MINIMUM_AVAILABLE));

    for &idx in &slots {
        let sentinel = ((idx as usize) + 1) * 0x1001;
        assert!(tls_set_value(idx, sentinel as *mut c_void));
    }
    for &idx in &slots {
        set_last_error(0x1337);
        let sentinel = ((idx as usize) + 1) * 0x1001;
        assert_eq!(tls_get_value(idx) as usize, sentinel);
        assert_eq!(get_last_error(), 0);
    }

    let last = *slots.last().expect("non-empty slots");
    for idx in slots {
        assert!(tls_free(idx));
    }
    assert!(!tls_free(last));
}

static GUARD_PAGE_ADDR: AtomicUsize = AtomicUsize::new(0);
static GUARD_PAGE_FAULTS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn guard_page_veh(info: *mut ExceptionPointers) -> i32 {
    if info.is_null() {
        return 0;
    }
    let record = unsafe { (*info).exception_record };
    if record.is_null() {
        return 0;
    }
    if unsafe { (*record).exception_code } != EXCEPTION_ACCESS_VIOLATION {
        return 0;
    }
    if unsafe { (*record).number_parameters } < 2 {
        return 0;
    }
    let fault_addr = unsafe { (*record).exception_information[1] };
    let base = GUARD_PAGE_ADDR.load(Ordering::Acquire);
    if base != 0 && fault_addr >= base && fault_addr < base + 4096 {
        let rc = unsafe {
            libc::mprotect(
                base as *mut c_void,
                4096,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        if rc == 0 {
            GUARD_PAGE_FAULTS.fetch_add(1, Ordering::AcqRel);
            return -1;
        }
    }
    0
}

#[test]
fn veh_guard_page_demand_commit() {
    install_signal_handlers();
    let page = unsafe {
        libc::mmap(
            null_mut(),
            4096,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(page, libc::MAP_FAILED);

    GUARD_PAGE_FAULTS.store(0, Ordering::Release);
    GUARD_PAGE_ADDR.store(page as usize, Ordering::Release);
    let veh = add_vectored_exception_handler(1, guard_page_veh);
    assert!(!veh.is_null());

    unsafe {
        (page as *mut u64).write_volatile(0xCAFE_BABE_u64);
    }
    let read_back = unsafe { (page as *const u64).read_volatile() };

    assert_eq!(read_back, 0xCAFE_BABE_u64);
    assert_eq!(GUARD_PAGE_FAULTS.load(Ordering::Acquire), 1);

    assert_eq!(remove_vectored_exception_handler(veh), 1);
    GUARD_PAGE_ADDR.store(0, Ordering::Release);
    assert_eq!(unsafe { libc::munmap(page, 4096) }, 0);
}

unsafe extern "win64" fn win64_worker_entry(param: *mut c_void) -> u32 {
    let gs_self: usize;
    unsafe {
        asm!(
            "mov {self_ptr}, gs:[0x30]",
            self_ptr = out(reg) gs_self,
            options(nostack, readonly, preserves_flags),
        );
    }
    if !param.is_null() {
        let slot = unsafe { &*(param as *const AtomicUsize) };
        slot.store(gs_self, Ordering::Release);
    }
    0x1234
}

#[test]
fn win64_thread_spawn_and_exit_code() {
    let observed_teb = Box::new(AtomicUsize::new(0));
    let done = Arc::new((Mutex::new(false), Condvar::new()));
    let done_cb = Arc::clone(&done);

    let thread = spawn_win64_thread(
        win64_worker_entry,
        (&raw const *observed_teb).cast_mut().cast::<c_void>(),
        0,
        false,
        Some(Box::new(move || {
            let (lock, cv) = &*done_cb;
            let mut finished = lock.lock().unwrap_or_else(|e| e.into_inner());
            *finished = true;
            cv.notify_all();
        })),
    )
    .expect("spawn_win64_thread failed");

    let (lock, cv) = &*done;
    let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    let (finished, timeout) = cv
        .wait_timeout_while(guard, Duration::from_secs(5), |done| !*done)
        .unwrap_or_else(|e| e.into_inner());
    assert!(!timeout.timed_out() && *finished);

    assert!(thread.exited.load(Ordering::Acquire));
    assert_ne!(thread.tid.load(Ordering::Acquire), 0);
    assert_eq!(thread.exit_code.load(Ordering::Acquire), 0x1234);
    assert_ne!(observed_teb.load(Ordering::Acquire), 0);
}

#[test]
fn rtl_capture_context_and_backtrace() {
    let teb = init_thread_teb();
    assert!(!teb.is_null());
    let (stack_limit, stack_base) = unsafe { ((*teb).stack_limit, (*teb).stack_base) };

    let mut ctx = Win64Context::default();
    let local_marker = 0u64;
    let stack_probe = (&raw const local_marker) as u64;
    unsafe { rtl_capture_context(&mut ctx) };

    assert_ne!(ctx.rip, 0);
    assert_ne!(ctx.rsp, 0);
    assert_ne!(ctx.context_flags, 0);
    assert!(ctx.rsp >= stack_limit as u64 && ctx.rsp <= stack_base as u64);
    assert!(ctx.rsp.abs_diff(stack_probe) < 64 * 1024);

    let mut frames = [null_mut::<c_void>(); 8];
    let mut hash = 0u32;
    let captured = unsafe {
        rtl_capture_stack_back_trace(0, frames.len() as u32, frames.as_mut_ptr(), &mut hash)
    };
    assert!(captured >= 1);
    assert!(!frames[0].is_null());
}

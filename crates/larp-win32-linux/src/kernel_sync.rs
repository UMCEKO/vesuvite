use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering,
};
use std::sync::{LazyLock, Mutex, Weak};

use larp_loader::linux::teb::set_last_error;

use crate::handles::{
    self, INFINITE, WAIT_FAILED, WaitEntry, WaitKind, current_tid, futex_wait, futex_wake,
    monotonic_ns,
};

const ERROR_SUCCESS: u32 = 0;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_ALREADY_EXISTS: u32 = 183;
const ERROR_TIMEOUT: u32 = 1460;

const SRW_WRITER_BIT: u32 = 0x8000_0000;
const SRW_WAITERS_BIT: u32 = 0x4000_0000;
const SRW_READER_MASK: u32 = 0x3FFF_FFFF;

const CONDITION_VARIABLE_LOCKMODE_SHARED: u32 = 0x1;
const CREATE_EVENT_MANUAL_RESET: u32 = 0x1;
const CREATE_EVENT_INITIAL_SET: u32 = 0x2;
const CREATE_MUTEX_INITIAL_OWNER: u32 = 0x1;
const CREATE_WAITABLE_TIMER_MANUAL_RESET: u32 = 0x1;
const INIT_ONCE_CHECK_ONLY: u32 = 0x1;
const INIT_ONCE_INIT_FAILED: u32 = 0x4;
const WINDOWS_EPOCH_DIFF_100NS: i64 = 116_444_736_000_000_000;

#[repr(C)]
pub struct SrwLock {
    pub state: AtomicU32,
    pub _pad: u32,
}

#[repr(C)]
pub struct ConditionVariable {
    pub seq: AtomicU32,
    pub _pad: u32,
}

#[repr(C)]
pub struct CriticalSection {
    pub debug_info: usize,
    pub lock_count: AtomicI32,
    pub recursion_count: AtomicU32,
    pub owning_thread: AtomicU32,
    pub _pad0: u32,
    pub futex_state: AtomicU32,
    pub spin_count: AtomicU32,
    pub _pad1: u64,
}

#[repr(C)]
pub struct InitOnce {
    pub state: AtomicU32,
    pub _pad: u32,
}

type InitOnceFn = unsafe extern "win64" fn(*mut InitOnce, *mut c_void, *mut *mut c_void) -> i32;

static NAMED_OBJECTS: LazyLock<Mutex<HashMap<String, Weak<WaitEntry>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static INIT_ONCE_CONTEXTS: LazyLock<Mutex<HashMap<usize, usize>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static ADDR_WAIT_TABLE: LazyLock<[AtomicU32; 256]> =
    LazyLock::new(|| std::array::from_fn(|_| AtomicU32::new(0)));

fn read_wide_name(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    unsafe {
        while *ptr.add(len) != 0 {
            len += 1;
        }
        if len == 0 {
            return None;
        }
        let slice = std::slice::from_raw_parts(ptr, len);
        Some(String::from_utf16_lossy(slice))
    }
}

fn read_ansi_name(ptr: *const i8) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    unsafe {
        while *ptr.add(len) != 0 {
            len += 1;
        }
        if len == 0 {
            return None;
        }
        let slice = std::slice::from_raw_parts(ptr.cast::<u8>(), len);
        Some(String::from_utf8_lossy(slice).into_owned())
    }
}

fn create_named_or_anon(name: Option<String>, make_kind: impl FnOnce() -> WaitKind) -> usize {
    if let Some(name) = name {
        let mut map = NAMED_OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&name).and_then(Weak::upgrade) {
            set_last_error(ERROR_ALREADY_EXISTS);
            return handles::insert_wait_entry(existing);
        }
        let handle = handles::insert_wait(make_kind());
        if let Some(entry) = handles::get_wait(handle) {
            map.insert(name, std::sync::Arc::downgrade(&entry));
        }
        set_last_error(ERROR_SUCCESS);
        handle
    } else {
        set_last_error(ERROR_SUCCESS);
        handles::insert_wait(make_kind())
    }
}

fn open_named(name: Option<String>) -> usize {
    let Some(name) = name else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let map = NAMED_OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = map.get(&name).and_then(Weak::upgrade) {
        set_last_error(ERROR_SUCCESS);
        handles::insert_wait_entry(existing)
    } else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        0
    }
}

fn addr_bucket(addr: *const c_void) -> &'static AtomicU32 {
    let h = ((addr as usize) >> 2).wrapping_mul(0x9E37_79B9);
    &ADDR_WAIT_TABLE[h & 255]
}

fn wait_for_seq_change(seq: &AtomicU32, expected: u32, timeout_ms: u32) -> bool {
    if timeout_ms == 0 {
        return false;
    }
    let deadline = if timeout_ms == INFINITE {
        None
    } else {
        Some(monotonic_ns().saturating_add(u64::from(timeout_ms).saturating_mul(1_000_000)))
    };
    loop {
        if seq.load(Ordering::Acquire) != expected {
            return true;
        }
        let rem = match deadline {
            Some(dl) => {
                let now = monotonic_ns();
                if now >= dl {
                    return false;
                }
                Some(dl - now)
            }
            None => None,
        };
        let rc = futex_wait(seq, expected, rem);
        if rc == -libc::ETIMEDOUT {
            return false;
        }
        if seq.load(Ordering::Acquire) != expected {
            return true;
        }
    }
}

fn cs_lock_slow(cs: &CriticalSection) {
    let spin = cs.spin_count.load(Ordering::Relaxed).min(4000);
    for _ in 0..spin {
        if cs
            .futex_state
            .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            return;
        }
        std::hint::spin_loop();
    }
    let mut c = match cs
        .futex_state
        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
    {
        Ok(_) => return,
        Err(c) => c,
    };
    loop {
        if c == 2
            || cs
                .futex_state
                .compare_exchange(1, 2, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            let _ = futex_wait(&cs.futex_state, 2, None);
        }
        c = cs.futex_state.swap(2, Ordering::Acquire);
        if c == 0 {
            return;
        }
    }
}

fn cs_unlock_raw(cs: &CriticalSection) {
    cs.owning_thread.store(0, Ordering::Release);
    if cs.futex_state.swap(0, Ordering::Release) == 2 {
        futex_wake(&cs.futex_state, 1);
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitializeSRWLock(lock: *mut SrwLock) {
    if !lock.is_null() {
        unsafe {
            (*lock).state.store(0, Ordering::Release);
            (*lock)._pad = 0;
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn TryAcquireSRWLockExclusive(lock: *mut SrwLock) -> u8 {
    if lock.is_null() {
        return 0;
    }
    let state = unsafe { &(*lock).state };
    u8::from(
        state
            .compare_exchange(0, SRW_WRITER_BIT, Ordering::Acquire, Ordering::Relaxed)
            .is_ok(),
    )
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn AcquireSRWLockExclusive(lock: *mut SrwLock) {
    if lock.is_null() {
        return;
    }
    let state = unsafe { &(*lock).state };
    if state
        .compare_exchange(0, SRW_WRITER_BIT, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
    {
        return;
    }
    for _ in 0..64 {
        if state.load(Ordering::Relaxed) == 0
            && state
                .compare_exchange_weak(0, SRW_WRITER_BIT, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            return;
        }
        std::hint::spin_loop();
    }
    loop {
        let cur = state.load(Ordering::Relaxed);
        if cur == 0 {
            if state
                .compare_exchange_weak(0, SRW_WRITER_BIT, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return;
            }
            continue;
        }
        let with_waiter = cur | SRW_WAITERS_BIT;
        if cur != with_waiter
            && state
                .compare_exchange_weak(cur, with_waiter, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            continue;
        }
        let _ = futex_wait(state, with_waiter, None);
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn ReleaseSRWLockExclusive(lock: *mut SrwLock) {
    if lock.is_null() {
        return;
    }
    let state = unsafe { &(*lock).state };
    let prev = state.swap(0, Ordering::Release);
    if (prev & SRW_WAITERS_BIT) != 0 {
        futex_wake(state, i32::MAX);
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn TryAcquireSRWLockShared(lock: *mut SrwLock) -> u8 {
    if lock.is_null() {
        return 0;
    }
    let state = unsafe { &(*lock).state };
    loop {
        let cur = state.load(Ordering::Acquire);
        if (cur & SRW_WRITER_BIT) != 0 || (cur & SRW_READER_MASK) == SRW_READER_MASK {
            return 0;
        }
        if state
            .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return 1;
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn AcquireSRWLockShared(lock: *mut SrwLock) {
    if lock.is_null() {
        return;
    }
    let state = unsafe { &(*lock).state };
    loop {
        let cur = state.load(Ordering::Acquire);
        if (cur & SRW_WRITER_BIT) == 0 && (cur & SRW_READER_MASK) < SRW_READER_MASK {
            if state
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return;
            }
            continue;
        }
        let with_waiter = cur | SRW_WAITERS_BIT;
        if cur != with_waiter
            && state
                .compare_exchange_weak(cur, with_waiter, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            continue;
        }
        let _ = futex_wait(state, with_waiter, None);
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn ReleaseSRWLockShared(lock: *mut SrwLock) {
    if lock.is_null() {
        return;
    }
    let state = unsafe { &(*lock).state };
    loop {
        let cur = state.load(Ordering::Acquire);
        let readers = cur & SRW_READER_MASK;
        if readers == 0 {
            return;
        }
        let next = if readers == 1 { 0 } else { cur - 1 };
        if state
            .compare_exchange_weak(cur, next, Ordering::Release, Ordering::Relaxed)
            .is_ok()
        {
            if readers == 1 && (cur & SRW_WAITERS_BIT) != 0 {
                futex_wake(state, i32::MAX);
            }
            return;
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitializeCriticalSection(cs: *mut CriticalSection) {
    let _ = unsafe { InitializeCriticalSectionAndSpinCount(cs, 0) };
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitializeCriticalSectionAndSpinCount(
    cs: *mut CriticalSection,
    spin_count: u32,
) -> i32 {
    if cs.is_null() {
        return 0;
    }
    unsafe {
        (*cs).debug_info = 0;
        (*cs).lock_count.store(-1, Ordering::Release);
        (*cs).recursion_count.store(0, Ordering::Release);
        (*cs).owning_thread.store(0, Ordering::Release);
        (*cs)._pad0 = 0;
        (*cs).futex_state.store(0, Ordering::Release);
        (*cs).spin_count.store(spin_count, Ordering::Release);
        (*cs)._pad1 = 0;
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitializeCriticalSectionEx(
    cs: *mut CriticalSection,
    spin_count: u32,
    _flags: u32,
) -> i32 {
    unsafe { InitializeCriticalSectionAndSpinCount(cs, spin_count) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SetCriticalSectionSpinCount(
    cs: *mut CriticalSection,
    spin_count: u32,
) -> u32 {
    if cs.is_null() {
        return 0;
    }
    unsafe { (*cs).spin_count.swap(spin_count, Ordering::Relaxed) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn EnterCriticalSection(cs: *mut CriticalSection) {
    if cs.is_null() {
        return;
    }
    let cs_ref = unsafe { &*cs };
    let tid = current_tid();
    if cs_ref.owning_thread.load(Ordering::Relaxed) == tid {
        cs_ref.recursion_count.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if cs_ref
        .futex_state
        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        cs_lock_slow(cs_ref);
    }
    cs_ref.owning_thread.store(tid, Ordering::Relaxed);
    cs_ref.recursion_count.store(1, Ordering::Relaxed);
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn TryEnterCriticalSection(cs: *mut CriticalSection) -> i32 {
    if cs.is_null() {
        return 0;
    }
    let cs_ref = unsafe { &*cs };
    let tid = current_tid();
    if cs_ref.owning_thread.load(Ordering::Relaxed) == tid {
        cs_ref.recursion_count.fetch_add(1, Ordering::Relaxed);
        return 1;
    }
    if cs_ref
        .futex_state
        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
    {
        cs_ref.owning_thread.store(tid, Ordering::Relaxed);
        cs_ref.recursion_count.store(1, Ordering::Relaxed);
        1
    } else {
        0
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn LeaveCriticalSection(cs: *mut CriticalSection) {
    if cs.is_null() {
        return;
    }
    let cs_ref = unsafe { &*cs };
    let prev = cs_ref.recursion_count.fetch_sub(1, Ordering::Relaxed);
    if prev > 1 {
        return;
    }
    cs_unlock_raw(cs_ref);
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn DeleteCriticalSection(cs: *mut CriticalSection) {
    if cs.is_null() {
        return;
    }
    unsafe {
        (*cs).owning_thread.store(0, Ordering::Release);
        (*cs).recursion_count.store(0, Ordering::Release);
        (*cs).futex_state.store(0, Ordering::Release);
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitializeConditionVariable(cv: *mut ConditionVariable) {
    if !cv.is_null() {
        unsafe {
            (*cv).seq.store(0, Ordering::Release);
            (*cv)._pad = 0;
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WakeConditionVariable(cv: *mut ConditionVariable) {
    if cv.is_null() {
        return;
    }
    let seq = unsafe { &(*cv).seq };
    seq.fetch_add(1, Ordering::Release);
    futex_wake(seq, 1);
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WakeAllConditionVariable(cv: *mut ConditionVariable) {
    if cv.is_null() {
        return;
    }
    let seq = unsafe { &(*cv).seq };
    seq.fetch_add(1, Ordering::Release);
    futex_wake(seq, i32::MAX);
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SleepConditionVariableCS(
    cv: *mut ConditionVariable,
    cs: *mut CriticalSection,
    timeout_ms: u32,
) -> i32 {
    if cv.is_null() || cs.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let seq = unsafe { &(*cv).seq };
    let cs_ref = unsafe { &*cs };
    let expected = seq.load(Ordering::Acquire);
    let saved_rec = cs_ref.recursion_count.swap(0, Ordering::Relaxed).max(1);
    cs_unlock_raw(cs_ref);

    let woke = wait_for_seq_change(seq, expected, timeout_ms);

    let tid = current_tid();
    if cs_ref
        .futex_state
        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        cs_lock_slow(cs_ref);
    }
    cs_ref.owning_thread.store(tid, Ordering::Relaxed);
    cs_ref.recursion_count.store(saved_rec, Ordering::Relaxed);

    if woke {
        1
    } else {
        set_last_error(ERROR_TIMEOUT);
        0
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SleepConditionVariableSRW(
    cv: *mut ConditionVariable,
    srw: *mut SrwLock,
    timeout_ms: u32,
    flags: u32,
) -> i32 {
    if cv.is_null() || srw.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let seq = unsafe { &(*cv).seq };
    let expected = seq.load(Ordering::Acquire);
    let shared = (flags & CONDITION_VARIABLE_LOCKMODE_SHARED) != 0;
    if shared {
        unsafe { ReleaseSRWLockShared(srw) };
    } else {
        unsafe { ReleaseSRWLockExclusive(srw) };
    }

    let woke = wait_for_seq_change(seq, expected, timeout_ms);

    if shared {
        unsafe { AcquireSRWLockShared(srw) };
    } else {
        unsafe { AcquireSRWLockExclusive(srw) };
    }

    if woke {
        1
    } else {
        set_last_error(ERROR_TIMEOUT);
        0
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitOnceInitialize(once: *mut InitOnce) {
    if !once.is_null() {
        unsafe {
            (*once).state.store(0, Ordering::Release);
            (*once)._pad = 0;
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitOnceExecuteOnce(
    once: *mut InitOnce,
    init_fn: Option<InitOnceFn>,
    param: *mut c_void,
    context: *mut *mut c_void,
) -> i32 {
    if once.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let state = unsafe { &(*once).state };
    loop {
        match state.load(Ordering::Acquire) {
            2 => {
                if !context.is_null() {
                    let map = INIT_ONCE_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
                    let val = map.get(&(once as usize)).copied().unwrap_or(0);
                    unsafe {
                        *context = val as *mut c_void;
                    }
                }
                return 1;
            }
            0 => {
                if state
                    .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    let mut ctx_val: *mut c_void = std::ptr::null_mut();
                    let ok = match init_fn {
                        Some(f) => unsafe { f(once, param, &mut ctx_val) != 0 },
                        None => true,
                    };
                    if ok {
                        if !ctx_val.is_null() {
                            let mut map =
                                INIT_ONCE_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
                            map.insert(once as usize, ctx_val as usize);
                        }
                        if !context.is_null() {
                            unsafe {
                                *context = ctx_val;
                            }
                        }
                        state.store(2, Ordering::Release);
                        futex_wake(state, i32::MAX);
                        return 1;
                    }
                    state.store(0, Ordering::Release);
                    futex_wake(state, i32::MAX);
                    return 0;
                }
            }
            _ => {
                let _ = futex_wait(state, 1, None);
            }
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitOnceBeginInitialize(
    once: *mut InitOnce,
    flags: u32,
    pending: *mut i32,
    context: *mut *mut c_void,
) -> i32 {
    if once.is_null() || pending.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let state = unsafe { &(*once).state };
    loop {
        match state.load(Ordering::Acquire) {
            2 => {
                if !context.is_null() {
                    let map = INIT_ONCE_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
                    let val = map.get(&(once as usize)).copied().unwrap_or(0);
                    unsafe {
                        *context = val as *mut c_void;
                    }
                }
                unsafe {
                    *pending = 0;
                }
                return 1;
            }
            0 => {
                if (flags & INIT_ONCE_CHECK_ONLY) != 0 {
                    unsafe {
                        *pending = 0;
                    }
                    return 0;
                }
                if state
                    .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    unsafe {
                        *pending = 1;
                    }
                    return 1;
                }
            }
            _ => {
                if (flags & INIT_ONCE_CHECK_ONLY) != 0 {
                    unsafe {
                        *pending = 0;
                    }
                    return 0;
                }
                let _ = futex_wait(state, 1, None);
            }
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitOnceComplete(
    once: *mut InitOnce,
    flags: u32,
    context: *mut c_void,
) -> i32 {
    if once.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let state = unsafe { &(*once).state };
    if (flags & INIT_ONCE_INIT_FAILED) != 0 {
        state.store(0, Ordering::Release);
    } else {
        if !context.is_null() {
            let mut map = INIT_ONCE_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
            map.insert(once as usize, context as usize);
        }
        state.store(2, Ordering::Release);
    }
    futex_wake(state, i32::MAX);
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateEventW(
    _sa: *const c_void,
    manual_reset: i32,
    initial_state: i32,
    name: *const u16,
) -> usize {
    create_named_or_anon(read_wide_name(name), || WaitKind::Event {
        manual_reset: manual_reset != 0,
        signaled: AtomicBool::new(initial_state != 0),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateEventA(
    _sa: *const c_void,
    manual_reset: i32,
    initial_state: i32,
    name: *const i8,
) -> usize {
    create_named_or_anon(read_ansi_name(name), || WaitKind::Event {
        manual_reset: manual_reset != 0,
        signaled: AtomicBool::new(initial_state != 0),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateEventExW(
    _sa: *const c_void,
    name: *const u16,
    flags: u32,
    _desired_access: u32,
) -> usize {
    create_named_or_anon(read_wide_name(name), || WaitKind::Event {
        manual_reset: (flags & CREATE_EVENT_MANUAL_RESET) != 0,
        signaled: AtomicBool::new((flags & CREATE_EVENT_INITIAL_SET) != 0),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateEventExA(
    _sa: *const c_void,
    name: *const i8,
    flags: u32,
    _desired_access: u32,
) -> usize {
    create_named_or_anon(read_ansi_name(name), || WaitKind::Event {
        manual_reset: (flags & CREATE_EVENT_MANUAL_RESET) != 0,
        signaled: AtomicBool::new((flags & CREATE_EVENT_INITIAL_SET) != 0),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn OpenEventW(
    _desired_access: u32,
    _inherit: i32,
    name: *const u16,
) -> usize {
    open_named(read_wide_name(name))
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn OpenEventA(
    _desired_access: u32,
    _inherit: i32,
    name: *const i8,
) -> usize {
    open_named(read_ansi_name(name))
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SetEvent(handle: usize) -> i32 {
    let Some(entry) = handles::get_wait(handle) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if !handles::set_event_entry(&entry) {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn ResetEvent(handle: usize) -> i32 {
    let Some(entry) = handles::get_wait(handle) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if !handles::reset_event_entry(&entry) {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn PulseEvent(handle: usize) -> i32 {
    let Some(entry) = handles::get_wait(handle) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if !handles::pulse_event_entry(&entry) {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateMutexW(
    _sa: *const c_void,
    initial_owner: i32,
    name: *const u16,
) -> usize {
    let owner = if initial_owner != 0 { current_tid() } else { 0 };
    let rec = u32::from(initial_owner != 0);
    create_named_or_anon(read_wide_name(name), || WaitKind::Mutex {
        owner_tid: AtomicU32::new(owner),
        recursion: AtomicU32::new(rec),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateMutexA(
    _sa: *const c_void,
    initial_owner: i32,
    name: *const i8,
) -> usize {
    let owner = if initial_owner != 0 { current_tid() } else { 0 };
    let rec = u32::from(initial_owner != 0);
    create_named_or_anon(read_ansi_name(name), || WaitKind::Mutex {
        owner_tid: AtomicU32::new(owner),
        recursion: AtomicU32::new(rec),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateMutexExW(
    _sa: *const c_void,
    name: *const u16,
    flags: u32,
    _desired_access: u32,
) -> usize {
    let owned = (flags & CREATE_MUTEX_INITIAL_OWNER) != 0;
    let owner = if owned { current_tid() } else { 0 };
    let rec = u32::from(owned);
    create_named_or_anon(read_wide_name(name), || WaitKind::Mutex {
        owner_tid: AtomicU32::new(owner),
        recursion: AtomicU32::new(rec),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateMutexExA(
    _sa: *const c_void,
    name: *const i8,
    flags: u32,
    _desired_access: u32,
) -> usize {
    let owned = (flags & CREATE_MUTEX_INITIAL_OWNER) != 0;
    let owner = if owned { current_tid() } else { 0 };
    let rec = u32::from(owned);
    create_named_or_anon(read_ansi_name(name), || WaitKind::Mutex {
        owner_tid: AtomicU32::new(owner),
        recursion: AtomicU32::new(rec),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn OpenMutexW(
    _desired_access: u32,
    _inherit: i32,
    name: *const u16,
) -> usize {
    open_named(read_wide_name(name))
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn OpenMutexA(
    _desired_access: u32,
    _inherit: i32,
    name: *const i8,
) -> usize {
    open_named(read_ansi_name(name))
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn ReleaseMutex(handle: usize) -> i32 {
    let Some(entry) = handles::get_wait(handle) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    match handles::release_mutex_entry(&entry, current_tid()) {
        Ok(()) => 1,
        Err(err) => {
            set_last_error(err);
            0
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateSemaphoreW(
    _sa: *const c_void,
    initial_count: i32,
    max_count: i32,
    name: *const u16,
) -> usize {
    if max_count <= 0 || initial_count < 0 || initial_count > max_count {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    create_named_or_anon(read_wide_name(name), || WaitKind::Semaphore {
        count: AtomicI32::new(initial_count),
        max_count,
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateSemaphoreA(
    _sa: *const c_void,
    initial_count: i32,
    max_count: i32,
    name: *const i8,
) -> usize {
    if max_count <= 0 || initial_count < 0 || initial_count > max_count {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    create_named_or_anon(read_ansi_name(name), || WaitKind::Semaphore {
        count: AtomicI32::new(initial_count),
        max_count,
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateSemaphoreExW(
    sa: *const c_void,
    initial_count: i32,
    max_count: i32,
    name: *const u16,
    _flags: u32,
    _desired_access: u32,
) -> usize {
    unsafe { CreateSemaphoreW(sa, initial_count, max_count, name) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn OpenSemaphoreW(
    _desired_access: u32,
    _inherit: i32,
    name: *const u16,
) -> usize {
    open_named(read_wide_name(name))
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn ReleaseSemaphore(
    handle: usize,
    release_count: i32,
    previous_count: *mut i32,
) -> i32 {
    if release_count <= 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(entry) = handles::get_wait(handle) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    match handles::release_semaphore_entry(&entry, release_count) {
        Ok(cur) => {
            if !previous_count.is_null() {
                unsafe {
                    *previous_count = cur;
                }
            }
            1
        }
        Err(err) => {
            set_last_error(err);
            0
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateWaitableTimerW(
    _sa: *const c_void,
    manual_reset: i32,
    name: *const u16,
) -> usize {
    create_named_or_anon(read_wide_name(name), || WaitKind::Timer {
        manual_reset: manual_reset != 0,
        signaled: AtomicBool::new(false),
        due_ns: AtomicU64::new(0),
        period_ms: AtomicU32::new(0),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateWaitableTimerA(
    _sa: *const c_void,
    manual_reset: i32,
    name: *const i8,
) -> usize {
    create_named_or_anon(read_ansi_name(name), || WaitKind::Timer {
        manual_reset: manual_reset != 0,
        signaled: AtomicBool::new(false),
        due_ns: AtomicU64::new(0),
        period_ms: AtomicU32::new(0),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateWaitableTimerExW(
    _sa: *const c_void,
    name: *const u16,
    flags: u32,
    _desired_access: u32,
) -> usize {
    create_named_or_anon(read_wide_name(name), || WaitKind::Timer {
        manual_reset: (flags & CREATE_WAITABLE_TIMER_MANUAL_RESET) != 0,
        signaled: AtomicBool::new(false),
        due_ns: AtomicU64::new(0),
        period_ms: AtomicU32::new(0),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn OpenWaitableTimerW(
    _desired_access: u32,
    _inherit: i32,
    name: *const u16,
) -> usize {
    open_named(read_wide_name(name))
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SetWaitableTimer(
    handle: usize,
    due_time: *const i64,
    period: i32,
    _completion_routine: *const c_void,
    _arg: *mut c_void,
    _resume: i32,
) -> i32 {
    if due_time.is_null() || period < 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(entry) = handles::get_wait(handle) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let raw_due = unsafe { *due_time };
    let now = monotonic_ns();
    let target_ns = if raw_due <= 0 {
        now.saturating_add(raw_due.unsigned_abs().saturating_mul(100))
    } else {
        let mut rt = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        unsafe {
            libc::clock_gettime(libc::CLOCK_REALTIME, &mut rt);
        }
        let now_ft = (rt.tv_sec)
            .saturating_mul(10_000_000)
            .saturating_add(rt.tv_nsec / 100)
            .saturating_add(WINDOWS_EPOCH_DIFF_100NS);
        let delta_100ns = raw_due.saturating_sub(now_ft).max(0) as u64;
        now.saturating_add(delta_100ns.saturating_mul(100))
    };
    if !handles::set_timer_entry(&entry, target_ns, period as u32) {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SetWaitableTimerEx(
    handle: usize,
    due_time: *const i64,
    period: i32,
    completion_routine: *const c_void,
    arg: *mut c_void,
    _wake_context: *const c_void,
    _tolerable_delay: u32,
) -> i32 {
    unsafe { SetWaitableTimer(handle, due_time, period, completion_routine, arg, 0) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CancelWaitableTimer(handle: usize) -> i32 {
    let Some(entry) = handles::get_wait(handle) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if !handles::cancel_timer_entry(&entry) {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WaitForSingleObject(handle: usize, timeout_ms: u32) -> u32 {
    handles::wait_single(handle, timeout_ms, false)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WaitForSingleObjectEx(
    handle: usize,
    timeout_ms: u32,
    alertable: i32,
) -> u32 {
    handles::wait_single(handle, timeout_ms, alertable != 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WaitForMultipleObjects(
    count: u32,
    handles_ptr: *const usize,
    wait_all: i32,
    timeout_ms: u32,
) -> u32 {
    unsafe { WaitForMultipleObjectsEx(count, handles_ptr, wait_all, timeout_ms, 0) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WaitForMultipleObjectsEx(
    count: u32,
    handles_ptr: *const usize,
    wait_all: i32,
    timeout_ms: u32,
    alertable: i32,
) -> u32 {
    if count == 0 || handles_ptr.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return WAIT_FAILED;
    }
    let slice = unsafe { std::slice::from_raw_parts(handles_ptr, count as usize) };
    handles::wait_multiple(slice, wait_all != 0, timeout_ms, alertable != 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SignalObjectAndWait(
    object_to_signal: usize,
    object_to_wait_on: usize,
    timeout_ms: u32,
    alertable: i32,
) -> u32 {
    let Some(entry) = handles::get_wait(object_to_signal) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return WAIT_FAILED;
    };
    let signaled = match &entry.kind {
        WaitKind::Event { .. } => unsafe { SetEvent(object_to_signal) != 0 },
        WaitKind::Mutex { .. } => unsafe { ReleaseMutex(object_to_signal) != 0 },
        WaitKind::Semaphore { .. } => unsafe {
            ReleaseSemaphore(object_to_signal, 1, std::ptr::null_mut()) != 0
        },
        _ => {
            set_last_error(ERROR_INVALID_HANDLE);
            false
        }
    };
    if !signaled {
        return WAIT_FAILED;
    }
    handles::wait_single(object_to_wait_on, timeout_ms, alertable != 0)
}

fn addr_equals(address: *const c_void, compare: *const c_void, size: usize) -> Option<bool> {
    let aligned = (address as usize).is_multiple_of(size);
    unsafe {
        match size {
            1 => {
                let a = (*(address as *const AtomicU8)).load(Ordering::Acquire);
                let b = std::ptr::read_unaligned(compare as *const u8);
                Some(a == b)
            }
            2 => {
                let a = if aligned {
                    (*(address as *const AtomicU16)).load(Ordering::Acquire)
                } else {
                    std::sync::atomic::fence(Ordering::SeqCst);
                    std::ptr::read_unaligned(address as *const u16)
                };
                let b = std::ptr::read_unaligned(compare as *const u16);
                Some(a == b)
            }
            4 => {
                let a = if aligned {
                    (*(address as *const AtomicU32)).load(Ordering::Acquire)
                } else {
                    std::sync::atomic::fence(Ordering::SeqCst);
                    std::ptr::read_unaligned(address as *const u32)
                };
                let b = std::ptr::read_unaligned(compare as *const u32);
                Some(a == b)
            }
            8 => {
                let a = if aligned {
                    (*(address as *const AtomicU64)).load(Ordering::Acquire)
                } else {
                    std::sync::atomic::fence(Ordering::SeqCst);
                    std::ptr::read_unaligned(address as *const u64)
                };
                let b = std::ptr::read_unaligned(compare as *const u64);
                Some(a == b)
            }
            _ => None,
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WaitOnAddress(
    address: *const c_void,
    compare_address: *const c_void,
    address_size: usize,
    timeout_ms: u32,
) -> i32 {
    if address.is_null() || compare_address.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(eq) = addr_equals(address, compare_address, address_size) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if !eq {
        return 1;
    }
    if timeout_ms == 0 {
        set_last_error(ERROR_TIMEOUT);
        return 0;
    }
    let deadline = if timeout_ms == INFINITE {
        None
    } else {
        Some(monotonic_ns().saturating_add(u64::from(timeout_ms).saturating_mul(1_000_000)))
    };
    let bucket = addr_bucket(address);
    loop {
        let seq = bucket.load(Ordering::Acquire);
        if !addr_equals(address, compare_address, address_size).unwrap_or(false) {
            return 1;
        }
        let rem = match deadline {
            Some(dl) => {
                let now = monotonic_ns();
                if now >= dl {
                    set_last_error(ERROR_TIMEOUT);
                    return 0;
                }
                Some(dl - now)
            }
            None => None,
        };
        let rc = futex_wait(bucket, seq, rem);
        if rc == -libc::ETIMEDOUT {
            set_last_error(ERROR_TIMEOUT);
            return 0;
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WakeByAddressSingle(address: *const c_void) {
    if address.is_null() {
        return;
    }
    let bucket = addr_bucket(address);
    bucket.fetch_add(1, Ordering::Release);
    futex_wake(bucket, i32::MAX);
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WakeByAddressAll(address: *const c_void) {
    if address.is_null() {
        return;
    }
    let bucket = addr_bucket(address);
    bucket.fetch_add(1, Ordering::Release);
    futex_wake(bucket, i32::MAX);
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn Sleep(ms: u32) {
    if ms == 0 {
        unsafe {
            libc::sched_yield();
        }
        return;
    }
    let mut req = libc::timespec {
        tv_sec: (ms / 1000) as libc::time_t,
        tv_nsec: ((ms % 1000) as libc::c_long) * 1_000_000,
    };
    let mut rem = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    loop {
        let rc = unsafe { libc::nanosleep(&req, &mut rem) };
        if rc == 0 {
            break;
        }
        let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if err != libc::EINTR {
            break;
        }
        req = rem;
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SleepEx(ms: u32, _alertable: i32) -> u32 {
    unsafe { Sleep(ms) };
    0
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SwitchToThread() -> i32 {
    unsafe {
        libc::sched_yield();
    }
    1
}

pub fn resolve(name: &str) -> Option<usize> {
    match name {
        "InitializeSRWLock" => Some(InitializeSRWLock as *const () as usize),
        "AcquireSRWLockExclusive" => Some(AcquireSRWLockExclusive as *const () as usize),
        "ReleaseSRWLockExclusive" => Some(ReleaseSRWLockExclusive as *const () as usize),
        "TryAcquireSRWLockExclusive" => Some(TryAcquireSRWLockExclusive as *const () as usize),
        "AcquireSRWLockShared" => Some(AcquireSRWLockShared as *const () as usize),
        "ReleaseSRWLockShared" => Some(ReleaseSRWLockShared as *const () as usize),
        "TryAcquireSRWLockShared" => Some(TryAcquireSRWLockShared as *const () as usize),
        "InitializeCriticalSection" => Some(InitializeCriticalSection as *const () as usize),
        "InitializeCriticalSectionAndSpinCount" => {
            Some(InitializeCriticalSectionAndSpinCount as *const () as usize)
        }
        "InitializeCriticalSectionEx" => Some(InitializeCriticalSectionEx as *const () as usize),
        "SetCriticalSectionSpinCount" => Some(SetCriticalSectionSpinCount as *const () as usize),
        "EnterCriticalSection" => Some(EnterCriticalSection as *const () as usize),
        "TryEnterCriticalSection" => Some(TryEnterCriticalSection as *const () as usize),
        "LeaveCriticalSection" => Some(LeaveCriticalSection as *const () as usize),
        "DeleteCriticalSection" => Some(DeleteCriticalSection as *const () as usize),
        "InitializeConditionVariable" => Some(InitializeConditionVariable as *const () as usize),
        "SleepConditionVariableCS" => Some(SleepConditionVariableCS as *const () as usize),
        "SleepConditionVariableSRW" => Some(SleepConditionVariableSRW as *const () as usize),
        "WakeConditionVariable" => Some(WakeConditionVariable as *const () as usize),
        "WakeAllConditionVariable" => Some(WakeAllConditionVariable as *const () as usize),
        "InitOnceInitialize" => Some(InitOnceInitialize as *const () as usize),
        "InitOnceExecuteOnce" => Some(InitOnceExecuteOnce as *const () as usize),
        "InitOnceBeginInitialize" => Some(InitOnceBeginInitialize as *const () as usize),
        "InitOnceComplete" => Some(InitOnceComplete as *const () as usize),
        "CreateEventW" => Some(CreateEventW as *const () as usize),
        "CreateEventA" => Some(CreateEventA as *const () as usize),
        "CreateEventExW" => Some(CreateEventExW as *const () as usize),
        "CreateEventExA" => Some(CreateEventExA as *const () as usize),
        "OpenEventW" => Some(OpenEventW as *const () as usize),
        "OpenEventA" => Some(OpenEventA as *const () as usize),
        "SetEvent" => Some(SetEvent as *const () as usize),
        "ResetEvent" => Some(ResetEvent as *const () as usize),
        "PulseEvent" => Some(PulseEvent as *const () as usize),
        "CreateMutexW" => Some(CreateMutexW as *const () as usize),
        "CreateMutexA" => Some(CreateMutexA as *const () as usize),
        "CreateMutexExW" => Some(CreateMutexExW as *const () as usize),
        "CreateMutexExA" => Some(CreateMutexExA as *const () as usize),
        "OpenMutexW" => Some(OpenMutexW as *const () as usize),
        "OpenMutexA" => Some(OpenMutexA as *const () as usize),
        "ReleaseMutex" => Some(ReleaseMutex as *const () as usize),
        "CreateSemaphoreW" => Some(CreateSemaphoreW as *const () as usize),
        "CreateSemaphoreA" => Some(CreateSemaphoreA as *const () as usize),
        "CreateSemaphoreExW" => Some(CreateSemaphoreExW as *const () as usize),
        "OpenSemaphoreW" => Some(OpenSemaphoreW as *const () as usize),
        "ReleaseSemaphore" => Some(ReleaseSemaphore as *const () as usize),
        "CreateWaitableTimerW" => Some(CreateWaitableTimerW as *const () as usize),
        "CreateWaitableTimerA" => Some(CreateWaitableTimerA as *const () as usize),
        "CreateWaitableTimerExW" => Some(CreateWaitableTimerExW as *const () as usize),
        "OpenWaitableTimerW" => Some(OpenWaitableTimerW as *const () as usize),
        "SetWaitableTimer" => Some(SetWaitableTimer as *const () as usize),
        "SetWaitableTimerEx" => Some(SetWaitableTimerEx as *const () as usize),
        "CancelWaitableTimer" => Some(CancelWaitableTimer as *const () as usize),
        "WaitForSingleObject" => Some(WaitForSingleObject as *const () as usize),
        "WaitForSingleObjectEx" => Some(WaitForSingleObjectEx as *const () as usize),
        "WaitForMultipleObjects" => Some(WaitForMultipleObjects as *const () as usize),
        "WaitForMultipleObjectsEx" => Some(WaitForMultipleObjectsEx as *const () as usize),
        "SignalObjectAndWait" => Some(SignalObjectAndWait as *const () as usize),
        "WaitOnAddress" => Some(WaitOnAddress as *const () as usize),
        "WakeByAddressSingle" => Some(WakeByAddressSingle as *const () as usize),
        "WakeByAddressAll" => Some(WakeByAddressAll as *const () as usize),
        "Sleep" => Some(Sleep as *const () as usize),
        "SleepEx" => Some(SleepEx as *const () as usize),
        "SwitchToThread" => Some(SwitchToThread as *const () as usize),
        _ => None,
    }
}

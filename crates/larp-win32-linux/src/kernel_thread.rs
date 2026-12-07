use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use larp_loader::linux::teb::{
    current_teb, fls_alloc, fls_free, fls_get_value, fls_set_value, set_last_error, tls_alloc,
    tls_free, tls_get_value, tls_set_value,
};
use larp_loader::linux::threads::{ThreadObject, Win64StartRoutine, spawn_win64_thread};

use crate::handles::{self, CURRENT_PROCESS_HANDLE, CURRENT_THREAD_HANDLE, WaitKind, current_tid};
use crate::kernel_fs::{FileTime, filetime_to_unix};

const ERROR_SUCCESS: u32 = 0;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_ENVVAR_NOT_FOUND: u32 = 203;
const STILL_ACTIVE: u32 = 259;

const CREATE_SUSPENDED: u32 = 0x0000_0004;

const RELATION_PROCESSOR_CORE: u32 = 0;
const RELATION_NUMA_NODE: u32 = 1;
const RELATION_CACHE: u32 = 2;
const RELATION_PROCESSOR_PACKAGE: u32 = 3;
const RELATION_GROUP: u32 = 4;
const RELATION_ALL: u32 = 0xFFFF;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GroupAffinity {
    pub mask: usize,
    pub group: u16,
    pub reserved: [u16; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ProcessorNumber {
    pub group: u16,
    pub number: u8,
    pub reserved: u8,
}

#[repr(C)]
struct StartupInfoW {
    cb: u32,
    reserved: *mut u16,
    desktop: *mut u16,
    title: *mut u16,
    x: u32,
    y: u32,
    x_size: u32,
    y_size: u32,
    x_count_chars: u32,
    y_count_chars: u32,
    fill_attribute: u32,
    flags: u32,
    show_window: u16,
    cb_reserved2: u16,
    lp_reserved2: *mut u8,
    std_input: *mut c_void,
    std_output: *mut c_void,
    std_error: *mut c_void,
}

#[repr(C)]
struct StartupInfoA {
    cb: u32,
    reserved: *mut c_char,
    desktop: *mut c_char,
    title: *mut c_char,
    x: u32,
    y: u32,
    x_size: u32,
    y_size: u32,
    x_count_chars: u32,
    y_count_chars: u32,
    fill_attribute: u32,
    flags: u32,
    show_window: u16,
    cb_reserved2: u16,
    lp_reserved2: *mut u8,
    std_input: *mut c_void,
    std_output: *mut c_void,
    std_error: *mut c_void,
}

static THREAD_REGISTRY: LazyLock<Mutex<HashMap<u32, Weak<ThreadObject>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static THREAD_NAMES: LazyLock<Mutex<HashMap<u32, String>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static THREAD_PRIORITIES: LazyLock<Mutex<HashMap<u32, i32>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub(crate) struct CoreTopology {
    pub mask: u64,
    pub efficiency_class: u8,
}

pub(crate) struct CacheTopology {
    pub level: u8,
    pub associativity: u8,
    pub line_size: u16,
    pub size_bytes: u32,
    pub cache_type: u32,
    pub mask: u64,
}

unsafe fn utf16_to_string(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    unsafe {
        while *ptr.add(len) != 0 {
            len += 1;
        }
        Some(String::from_utf16_lossy(std::slice::from_raw_parts(
            ptr, len,
        )))
    }
}

unsafe fn cstr_to_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    unsafe { Some(CStr::from_ptr(ptr).to_string_lossy().into_owned()) }
}

fn thread_object_for_handle(h: *mut c_void) -> Option<Arc<ThreadObject>> {
    let entry = handles::get_wait(h as usize)?;
    match &entry.kind {
        WaitKind::Thread(obj) => Some(Arc::clone(obj)),
        _ => None,
    }
}

fn tid_for_thread_handle(h: *mut c_void) -> Option<u32> {
    if h as usize == CURRENT_THREAD_HANDLE {
        return Some(current_tid());
    }
    thread_object_for_handle(h).map(|obj| obj.tid.load(Ordering::Acquire))
}

fn online_cpu_count() -> u32 {
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    if n > 0 { n as u32 } else { 1 }
}

fn parse_cpu_list_mask(s: &str) -> u64 {
    let mut mask = 0u64;
    for part in s.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.parse::<u32>(), b.parse::<u32>()) {
                for cpu in lo..=hi.min(63) {
                    mask |= 1u64 << cpu;
                }
            }
        } else if let Ok(cpu) = part.parse::<u32>() {
            if cpu < 64 {
                mask |= 1u64 << cpu;
            }
        }
    }
    mask
}

fn parse_cache_size(s: &str) -> u32 {
    let t = s.trim();
    if let Some(n) = t.strip_suffix('K').and_then(|v| v.parse::<u32>().ok()) {
        n.saturating_mul(1024)
    } else if let Some(n) = t.strip_suffix('M').and_then(|v| v.parse::<u32>().ok()) {
        n.saturating_mul(1024 * 1024)
    } else {
        t.parse::<u32>().unwrap_or(0)
    }
}

pub(crate) fn query_topology() -> (Vec<CoreTopology>, Vec<CacheTopology>) {
    let count = online_cpu_count().min(64);
    let mut core_masks: BTreeMap<u64, u8> = BTreeMap::new();
    let mut seen_caches: BTreeSet<(u8, u32, u64)> = BTreeSet::new();
    let mut caches = Vec::new();

    for cpu in 0..count {
        let base = format!("/sys/devices/system/cpu/cpu{cpu}");
        let sibs = std::fs::read_to_string(format!("{base}/topology/thread_siblings_list"))
            .map(|s| parse_cpu_list_mask(&s))
            .unwrap_or(1u64 << cpu);
        let mask = if sibs == 0 { 1u64 << cpu } else { sibs };
        let cap = std::fs::read_to_string(format!("{base}/cpu_capacity"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(1024);
        let eff = if cap >= 1024 { 1 } else { 0 };
        core_masks.entry(mask).or_insert(eff);

        for idx in 0..8 {
            let cdir = format!("{base}/cache/index{idx}");
            let Ok(level_s) = std::fs::read_to_string(format!("{cdir}/level")) else {
                continue;
            };
            let level = level_s.trim().parse::<u8>().unwrap_or(0);
            if level == 0 {
                continue;
            }
            let ctype = match std::fs::read_to_string(format!("{cdir}/type"))
                .unwrap_or_default()
                .trim()
            {
                "Instruction" => 1u32,
                "Data" => 2u32,
                _ => 0u32,
            };
            let shared = std::fs::read_to_string(format!("{cdir}/shared_cpu_list"))
                .map(|s| parse_cpu_list_mask(&s))
                .unwrap_or(mask);
            let shared_mask = if shared == 0 { mask } else { shared };
            if !seen_caches.insert((level, ctype, shared_mask)) {
                continue;
            }
            let size_bytes = std::fs::read_to_string(format!("{cdir}/size"))
                .map(|s| parse_cache_size(&s))
                .unwrap_or(0);
            let line_size = std::fs::read_to_string(format!("{cdir}/coherency_line_size"))
                .ok()
                .and_then(|s| s.trim().parse::<u16>().ok())
                .unwrap_or(64);
            let assoc = std::fs::read_to_string(format!("{cdir}/ways_of_associativity"))
                .ok()
                .and_then(|s| s.trim().parse::<u8>().ok())
                .unwrap_or(8);
            caches.push(CacheTopology {
                level,
                associativity: assoc,
                line_size,
                size_bytes,
                cache_type: ctype,
                mask: shared_mask,
            });
        }
    }

    let min_eff = core_masks.values().copied().min().unwrap_or(0);
    let cores: Vec<CoreTopology> = core_masks
        .into_iter()
        .map(|(mask, eff)| CoreTopology {
            mask,
            efficiency_class: eff.saturating_sub(min_eff),
        })
        .collect();
    (cores, caches)
}

pub(crate) fn build_logical_processor_info_ex(relation: u32) -> Vec<u8> {
    let (cores, caches) = query_topology();
    let all_mask = cores.iter().fold(0u64, |acc, c| acc | c.mask);
    let active_count = online_cpu_count().min(64) as u8;
    let mut out = Vec::new();

    if relation == RELATION_PROCESSOR_CORE || relation == RELATION_ALL {
        for core in &cores {
            let mut rec = [0u8; 48];
            rec[0..4].copy_from_slice(&RELATION_PROCESSOR_CORE.to_le_bytes());
            rec[4..8].copy_from_slice(&48u32.to_le_bytes());
            rec[8] = u8::from(core.mask.count_ones() > 1);
            rec[9] = core.efficiency_class;
            rec[30..32].copy_from_slice(&1u16.to_le_bytes());
            rec[32..40].copy_from_slice(&core.mask.to_le_bytes());
            rec[40..42].copy_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&rec);
        }
    }

    if relation == RELATION_NUMA_NODE || relation == RELATION_ALL {
        let mut rec = [0u8; 48];
        rec[0..4].copy_from_slice(&RELATION_NUMA_NODE.to_le_bytes());
        rec[4..8].copy_from_slice(&48u32.to_le_bytes());
        rec[32..40].copy_from_slice(&all_mask.to_le_bytes());
        rec[40..42].copy_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&rec);
    }

    if relation == RELATION_CACHE || relation == RELATION_ALL {
        for cache in &caches {
            let mut rec = [0u8; 56];
            rec[0..4].copy_from_slice(&RELATION_CACHE.to_le_bytes());
            rec[4..8].copy_from_slice(&56u32.to_le_bytes());
            rec[8] = cache.level;
            rec[9] = cache.associativity;
            rec[10..12].copy_from_slice(&cache.line_size.to_le_bytes());
            rec[12..16].copy_from_slice(&cache.size_bytes.to_le_bytes());
            rec[16..20].copy_from_slice(&cache.cache_type.to_le_bytes());
            rec[38..40].copy_from_slice(&1u16.to_le_bytes());
            rec[40..48].copy_from_slice(&cache.mask.to_le_bytes());
            rec[48..50].copy_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&rec);
        }
    }

    if relation == RELATION_PROCESSOR_PACKAGE || relation == RELATION_ALL {
        let mut rec = [0u8; 48];
        rec[0..4].copy_from_slice(&RELATION_PROCESSOR_PACKAGE.to_le_bytes());
        rec[4..8].copy_from_slice(&48u32.to_le_bytes());
        rec[30..32].copy_from_slice(&1u16.to_le_bytes());
        rec[32..40].copy_from_slice(&all_mask.to_le_bytes());
        rec[40..42].copy_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&rec);
    }

    if relation == RELATION_GROUP || relation == RELATION_ALL {
        let mut rec = [0u8; 80];
        rec[0..4].copy_from_slice(&RELATION_GROUP.to_le_bytes());
        rec[4..8].copy_from_slice(&80u32.to_le_bytes());
        rec[8..10].copy_from_slice(&1u16.to_le_bytes());
        rec[10..12].copy_from_slice(&1u16.to_le_bytes());
        rec[32] = active_count;
        rec[33] = active_count;
        rec[72..80].copy_from_slice(&all_mask.to_le_bytes());
        out.extend_from_slice(&rec);
    }

    out
}

pub(crate) unsafe extern "win64" fn get_logical_processor_information_ex(
    relationship: u32,
    buffer: *mut u8,
    return_length: *mut u32,
) -> i32 {
    if return_length.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let bytes = build_logical_processor_info_ex(relationship);
    let needed = bytes.len() as u32;
    let avail = unsafe { *return_length };
    unsafe { *return_length = needed };
    if buffer.is_null() || avail < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len()) };
    1
}

pub(crate) fn spawn_win32_thread(
    stack_size: usize,
    entry: Win64StartRoutine,
    parameter: *mut c_void,
    suspended: bool,
    thread_id: *mut u32,
) -> Option<usize> {
    let obj = spawn_win64_thread(entry, parameter, stack_size, suspended, None).ok()?;
    let tid = obj.tid.load(Ordering::Acquire);
    if !thread_id.is_null() {
        unsafe { *thread_id = tid };
    }
    if let Ok(mut reg) = THREAD_REGISTRY.lock() {
        reg.insert(tid, Arc::downgrade(&obj));
    }
    Some(handles::insert_thread_wait(obj))
}

unsafe extern "win64" fn create_thread(
    _security_attributes: *const c_void,
    stack_size: usize,
    start_address: Option<Win64StartRoutine>,
    parameter: *mut c_void,
    creation_flags: u32,
    thread_id: *mut u32,
) -> *mut c_void {
    let Some(entry) = start_address else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    let suspended = (creation_flags & CREATE_SUSPENDED) != 0;
    match spawn_win32_thread(stack_size, entry, parameter, suspended, thread_id) {
        Some(h) => h as *mut c_void,
        None => {
            set_last_error(ERROR_ACCESS_DENIED);
            std::ptr::null_mut()
        }
    }
}

unsafe extern "win64" fn get_current_thread() -> *mut c_void {
    CURRENT_THREAD_HANDLE as *mut c_void
}

unsafe extern "win64" fn get_current_process() -> *mut c_void {
    CURRENT_PROCESS_HANDLE as *mut c_void
}

unsafe extern "win64" fn get_current_thread_id() -> u32 {
    current_tid()
}

unsafe extern "win64" fn get_current_process_id() -> u32 {
    unsafe { libc::getpid() as u32 }
}

unsafe extern "win64" fn get_process_id(process: *mut c_void) -> u32 {
    if process as usize == CURRENT_PROCESS_HANDLE {
        unsafe { libc::getpid() as u32 }
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}

unsafe extern "win64" fn get_thread_id(thread: *mut c_void) -> u32 {
    if let Some(tid) = tid_for_thread_handle(thread) {
        tid
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}

unsafe extern "win64" fn open_thread(
    _desired_access: u32,
    _inherit_handle: i32,
    thread_id: u32,
) -> *mut c_void {
    if thread_id == current_tid() {
        return CURRENT_THREAD_HANDLE as *mut c_void;
    }
    let found = THREAD_REGISTRY
        .lock()
        .ok()
        .and_then(|reg| reg.get(&thread_id).and_then(Weak::upgrade));
    if let Some(obj) = found {
        handles::insert_thread_wait(obj) as *mut c_void
    } else {
        set_last_error(ERROR_INVALID_PARAMETER);
        std::ptr::null_mut()
    }
}

unsafe extern "win64" fn resume_thread(thread: *mut c_void) -> u32 {
    if thread as usize == CURRENT_THREAD_HANDLE {
        return 0;
    }
    let Some(obj) = thread_object_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return u32::MAX;
    };
    obj.resume()
}

unsafe extern "win64" fn suspend_thread(thread: *mut c_void) -> u32 {
    if thread as usize == CURRENT_THREAD_HANDLE {
        return 0;
    }
    let Some(obj) = thread_object_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return u32::MAX;
    };
    obj.suspend()
}

unsafe extern "win64" fn get_exit_code_thread(thread: *mut c_void, exit_code: *mut u32) -> i32 {
    if exit_code.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if thread as usize == CURRENT_THREAD_HANDLE {
        unsafe { *exit_code = STILL_ACTIVE };
        return 1;
    }
    let Some(obj) = thread_object_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let code = if obj.exited.load(Ordering::Acquire) {
        obj.exit_code.load(Ordering::Acquire)
    } else {
        STILL_ACTIVE
    };
    unsafe { *exit_code = code };
    1
}

unsafe extern "win64" fn get_exit_code_process(process: *mut c_void, exit_code: *mut u32) -> i32 {
    if exit_code.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if process as usize == CURRENT_PROCESS_HANDLE {
        unsafe { *exit_code = STILL_ACTIVE };
        1
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}

unsafe extern "win64" fn terminate_thread(thread: *mut c_void, exit_code: u32) -> i32 {
    if thread as usize == CURRENT_THREAD_HANDLE {
        unsafe { exit_thread(exit_code) };
    }
    set_last_error(ERROR_ACCESS_DENIED);
    0
}

unsafe extern "win64" fn exit_thread(exit_code: u32) -> ! {
    larp_loader::linux::threads::finish_current_thread(exit_code);
    unsafe { libc::pthread_exit((exit_code as usize) as *mut c_void) }
}

unsafe extern "win64" fn exit_process(exit_code: u32) -> ! {
    unsafe { libc::_exit(exit_code as i32) }
}

unsafe extern "win64" fn terminate_process(process: *mut c_void, exit_code: u32) -> i32 {
    if process as usize == CURRENT_PROCESS_HANDLE {
        unsafe { libc::_exit(exit_code as i32) }
    }
    set_last_error(ERROR_INVALID_HANDLE);
    0
}

unsafe extern "win64" fn set_thread_priority(thread: *mut c_void, priority: i32) -> i32 {
    let Some(tid) = tid_for_thread_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if let Ok(mut map) = THREAD_PRIORITIES.lock() {
        map.insert(tid, priority);
    }
    // Map Win32 thread priority (-15..+15) to Linux nice value best-effort.
    let nice = match priority {
        ..=-15 => 19,
        -14..=-2 => 10,
        -1 => 5,
        0 => 0,
        1 => -2,
        2 => -5,
        3.. => -10,
    };
    let _ = unsafe { libc::setpriority(libc::PRIO_PROCESS, tid as libc::id_t, nice) };
    1
}

unsafe extern "win64" fn get_thread_priority(thread: *mut c_void) -> i32 {
    let Some(tid) = tid_for_thread_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0x7FFF_FFFF;
    };
    THREAD_PRIORITIES
        .lock()
        .ok()
        .and_then(|map| map.get(&tid).copied())
        .unwrap_or(0)
}

unsafe extern "win64" fn set_process_priority_boost(
    _process: *mut c_void,
    _disable_boost: i32,
) -> i32 {
    1
}

fn sched_tid_for_handle(h: *mut c_void) -> Option<libc::pid_t> {
    if h as usize == CURRENT_THREAD_HANDLE {
        return Some(0);
    }
    thread_object_for_handle(h).map(|obj| obj.tid.load(Ordering::Acquire) as libc::pid_t)
}

fn mask_to_cpuset(mask: usize) -> libc::cpu_set_t {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for bit in 0..usize::BITS.min(64) {
            if (mask & (1usize << bit)) != 0 {
                libc::CPU_SET(bit as usize, &mut set);
            }
        }
        set
    }
}

fn cpuset_to_mask(set: &libc::cpu_set_t) -> usize {
    let mut mask = 0usize;
    for bit in 0..usize::BITS.min(64) {
        if unsafe { libc::CPU_ISSET(bit as usize, set) } {
            mask |= 1usize << bit;
        }
    }
    mask
}

unsafe extern "win64" fn set_thread_affinity_mask(
    thread: *mut c_void,
    affinity_mask: usize,
) -> usize {
    if affinity_mask == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(pid) = sched_tid_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut prev_set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let prev = if unsafe {
        libc::sched_getaffinity(pid, std::mem::size_of::<libc::cpu_set_t>(), &mut prev_set)
    } == 0
    {
        cpuset_to_mask(&prev_set)
    } else {
        1
    };
    let set = mask_to_cpuset(affinity_mask);
    let _ = unsafe { libc::sched_setaffinity(pid, std::mem::size_of::<libc::cpu_set_t>(), &set) };
    if prev == 0 { affinity_mask } else { prev }
}

unsafe extern "win64" fn set_thread_group_affinity(
    thread: *mut c_void,
    group_affinity: *const GroupAffinity,
    previous_group_affinity: *mut GroupAffinity,
) -> i32 {
    if group_affinity.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let ga = unsafe { *group_affinity };
    let prev_mask = unsafe { set_thread_affinity_mask(thread, ga.mask) };
    if prev_mask == 0 {
        return 0;
    }
    if !previous_group_affinity.is_null() {
        unsafe {
            *previous_group_affinity = GroupAffinity {
                mask: prev_mask,
                group: 0,
                reserved: [0; 3],
            };
        }
    }
    1
}

unsafe extern "win64" fn get_thread_group_affinity(
    thread: *mut c_void,
    group_affinity: *mut GroupAffinity,
) -> i32 {
    if group_affinity.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(pid) = sched_tid_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let mask = if unsafe {
        libc::sched_getaffinity(pid, std::mem::size_of::<libc::cpu_set_t>(), &mut set)
    } == 0
    {
        cpuset_to_mask(&set)
    } else {
        let count = online_cpu_count().min(64);
        if count == 64 {
            usize::MAX
        } else {
            (1usize << count) - 1
        }
    };
    unsafe {
        *group_affinity = GroupAffinity {
            mask,
            group: 0,
            reserved: [0; 3],
        };
    }
    1
}

unsafe extern "win64" fn get_process_affinity_mask(
    process: *mut c_void,
    process_affinity_mask: *mut usize,
    system_affinity_mask: *mut usize,
) -> i32 {
    if process as usize != CURRENT_PROCESS_HANDLE {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let proc_mask =
        if unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) }
            == 0
        {
            cpuset_to_mask(&set)
        } else {
            let count = online_cpu_count().min(64);
            if count == 64 {
                usize::MAX
            } else {
                (1usize << count) - 1
            }
        };
    let count = online_cpu_count().min(64);
    let sys_mask = if count == 64 {
        usize::MAX
    } else {
        (1usize << count) - 1
    };
    unsafe {
        if !process_affinity_mask.is_null() {
            *process_affinity_mask = proc_mask;
        }
        if !system_affinity_mask.is_null() {
            *system_affinity_mask = sys_mask;
        }
    }
    1
}

unsafe extern "win64" fn set_thread_ideal_processor(
    _thread: *mut c_void,
    ideal_processor: u32,
) -> u32 {
    ideal_processor
}

unsafe extern "win64" fn set_thread_ideal_processor_ex(
    _thread: *mut c_void,
    ideal_processor: *const ProcessorNumber,
    previous_ideal_processor: *mut ProcessorNumber,
) -> i32 {
    if ideal_processor.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !previous_ideal_processor.is_null() {
        unsafe { *previous_ideal_processor = *ideal_processor };
    }
    1
}

unsafe extern "win64" fn set_thread_description(
    thread: *mut c_void,
    description: *const u16,
) -> i32 {
    let Some(tid) = tid_for_thread_handle(thread) else {
        return -2147024890i32;
    };
    let name = unsafe { utf16_to_string(description) }.unwrap_or_default();
    if let Ok(mut map) = THREAD_NAMES.lock() {
        map.insert(tid, name.clone());
    }
    if thread as usize == CURRENT_THREAD_HANDLE || tid == current_tid() {
        let end = name.floor_char_boundary(15);
        if let Ok(c) = CString::new(&name[..end]) {
            unsafe { libc::pthread_setname_np(libc::pthread_self(), c.as_ptr()) };
        }
    }
    0
}

unsafe extern "win64" fn get_thread_description(
    thread: *mut c_void,
    description: *mut *mut u16,
) -> i32 {
    if description.is_null() {
        return -2147024809i32;
    }
    let Some(tid) = tid_for_thread_handle(thread) else {
        return -2147024890i32;
    };
    let name = THREAD_NAMES
        .lock()
        .ok()
        .and_then(|map| map.get(&tid).cloned())
        .unwrap_or_default();
    let units: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
    let buf = unsafe {
        crate::kernel_mem::LocalAlloc(0, units.len() * std::mem::size_of::<u16>()) as *mut u16
    };
    if buf.is_null() {
        return -2147024882i32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len());
        *description = buf;
    }
    0
}

unsafe extern "win64" fn get_current_thread_stack_limits(
    low_limit: *mut usize,
    high_limit: *mut usize,
) {
    let (low, high) = match current_teb() {
        Some(teb) if !teb.is_null() => unsafe { ((*teb).stack_limit, (*teb).stack_base) },
        _ => (0, 0),
    };
    unsafe {
        if !low_limit.is_null() {
            *low_limit = low;
        }
        if !high_limit.is_null() {
            *high_limit = high;
        }
    }
}

unsafe extern "win64" fn get_startup_info_w(startup_info: *mut StartupInfoW) {
    if startup_info.is_null() {
        return;
    }
    unsafe {
        std::ptr::write_bytes(startup_info, 0, 1);
        (*startup_info).cb = std::mem::size_of::<StartupInfoW>() as u32;
    }
}

unsafe extern "win64" fn get_startup_info_a(startup_info: *mut StartupInfoA) {
    if startup_info.is_null() {
        return;
    }
    unsafe {
        std::ptr::write_bytes(startup_info, 0, 1);
        (*startup_info).cb = std::mem::size_of::<StartupInfoA>() as u32;
    }
}

unsafe extern "win64" fn get_current_processor_number() -> u32 {
    let cpu = unsafe { libc::sched_getcpu() };
    if cpu < 0 { 0 } else { cpu as u32 }
}

unsafe extern "win64" fn get_current_processor_number_ex(proc_number: *mut ProcessorNumber) {
    if proc_number.is_null() {
        return;
    }
    let cpu = unsafe { libc::sched_getcpu() };
    unsafe {
        *proc_number = ProcessorNumber {
            group: 0,
            number: if cpu < 0 { 0 } else { cpu as u8 },
            reserved: 0,
        };
    }
}

pub(crate) unsafe extern "win64" fn is_processor_feature_present(feature: u32) -> i32 {
    let supported = match feature {
        2 | 3 | 6 | 8 | 10 | 12 | 14 | 17 | 23 | 32 => true,
        13 => std::is_x86_feature_detected!("sse3"),
        36 => std::is_x86_feature_detected!("ssse3"),
        37 => std::is_x86_feature_detected!("sse4.1"),
        38 => std::is_x86_feature_detected!("sse4.2"),
        39 => std::is_x86_feature_detected!("avx"),
        40 => std::is_x86_feature_detected!("avx2"),
        41 => std::is_x86_feature_detected!("avx512f"),
        _ => false,
    };
    i32::from(supported)
}

unsafe extern "win64" fn switch_to_thread() -> i32 {
    std::thread::yield_now();
    1
}

unsafe extern "win64" fn win_tls_alloc() -> u32 {
    tls_alloc()
}

unsafe extern "win64" fn win_tls_free(index: u32) -> i32 {
    i32::from(tls_free(index))
}

unsafe extern "win64" fn win_tls_get_value(index: u32) -> *mut c_void {
    set_last_error(ERROR_SUCCESS);
    tls_get_value(index)
}

unsafe extern "win64" fn win_tls_set_value(index: u32, val: *mut c_void) -> i32 {
    i32::from(tls_set_value(index, val))
}

pub(crate) unsafe extern "win64" fn win_fls_alloc(
    callback: Option<unsafe extern "win64" fn(*mut c_void)>,
) -> u32 {
    fls_alloc(callback)
}

pub(crate) unsafe extern "win64" fn win_fls_free(index: u32) -> i32 {
    i32::from(fls_free(index))
}

pub(crate) unsafe extern "win64" fn win_fls_get_value(index: u32) -> *mut c_void {
    set_last_error(ERROR_SUCCESS);
    fls_get_value(index)
}

pub(crate) unsafe extern "win64" fn win_fls_set_value(index: u32, val: *mut c_void) -> i32 {
    i32::from(fls_set_value(index, val))
}

fn build_cmdline_string() -> String {
    let mut out = String::new();
    for (i, arg) in std::env::args().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        if arg.contains(' ') || arg.is_empty() {
            out.push('"');
            out.push_str(&arg);
            out.push('"');
        } else {
            out.push_str(&arg);
        }
    }
    out
}

unsafe extern "win64" fn get_command_line_a() -> *const c_char {
    static CMDLINE_A: OnceLock<CString> = OnceLock::new();
    CMDLINE_A
        .get_or_init(|| {
            CString::new(build_cmdline_string()).unwrap_or_else(|_| CString::new("").unwrap())
        })
        .as_ptr()
}

unsafe extern "win64" fn get_command_line_w() -> *const u16 {
    static CMDLINE_W: OnceLock<Vec<u16>> = OnceLock::new();
    CMDLINE_W
        .get_or_init(|| {
            build_cmdline_string()
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect()
        })
        .as_ptr()
}

unsafe extern "win64" fn get_environment_variable_w(
    name: *const u16,
    buffer: *mut u16,
    size: u32,
) -> u32 {
    let Some(key) = (unsafe { utf16_to_string(name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Ok(val) = std::env::var(&key) else {
        set_last_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    };
    let units: Vec<u16> = val.encode_utf16().collect();
    if buffer.is_null() || (size as usize) <= units.len() {
        return (units.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buffer, units.len());
        *buffer.add(units.len()) = 0;
    }
    units.len() as u32
}

unsafe extern "win64" fn get_environment_variable_a(
    name: *const c_char,
    buffer: *mut u8,
    size: u32,
) -> u32 {
    let Some(key) = (unsafe { cstr_to_string(name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Ok(val) = std::env::var(&key) else {
        set_last_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    };
    let bytes = val.as_bytes();
    if buffer.is_null() || (size as usize) <= bytes.len() {
        return (bytes.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len());
        *buffer.add(bytes.len()) = 0;
    }
    bytes.len() as u32
}

unsafe extern "win64" fn set_environment_variable_w(name: *const u16, value: *const u16) -> i32 {
    let Some(key) = (unsafe { utf16_to_string(name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if value.is_null() {
        unsafe { std::env::remove_var(&key) };
    } else if let Some(val) = unsafe { utf16_to_string(value) } {
        unsafe { std::env::set_var(&key, &val) };
    }
    1
}

unsafe extern "win64" fn set_environment_variable_a(
    name: *const c_char,
    value: *const c_char,
) -> i32 {
    let Some(key) = (unsafe { cstr_to_string(name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if value.is_null() {
        unsafe { std::env::remove_var(&key) };
    } else if let Some(val) = unsafe { cstr_to_string(value) } {
        unsafe { std::env::set_var(&key, &val) };
    }
    1
}

unsafe extern "win64" fn get_environment_strings_w() -> *mut u16 {
    let mut units = Vec::new();
    for (k, v) in std::env::vars() {
        units.extend(k.encode_utf16());
        units.push(b'=' as u16);
        units.extend(v.encode_utf16());
        units.push(0);
    }
    units.push(0);
    let ptr = unsafe { libc::malloc(units.len() * std::mem::size_of::<u16>()) as *mut u16 };
    if ptr.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { std::ptr::copy_nonoverlapping(units.as_ptr(), ptr, units.len()) };
    ptr
}

unsafe extern "win64" fn free_environment_strings_w(env: *mut u16) -> i32 {
    if !env.is_null() {
        unsafe { libc::free(env.cast()) };
    }
    1
}

unsafe extern "win64" fn get_current_directory_w(buffer_length: u32, buffer: *mut u16) -> u32 {
    let Ok(dir) = std::env::current_dir() else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return 0;
    };
    let units: Vec<u16> = dir.to_string_lossy().encode_utf16().collect();
    if buffer.is_null() || (buffer_length as usize) <= units.len() {
        return (units.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buffer, units.len());
        *buffer.add(units.len()) = 0;
    }
    units.len() as u32
}

unsafe extern "win64" fn get_current_directory_a(buffer_length: u32, buffer: *mut u8) -> u32 {
    let Ok(dir) = std::env::current_dir() else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return 0;
    };
    let s = dir.to_string_lossy();
    let bytes = s.as_bytes();
    if buffer.is_null() || (buffer_length as usize) <= bytes.len() {
        return (bytes.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len());
        *buffer.add(bytes.len()) = 0;
    }
    bytes.len() as u32
}

unsafe extern "win64" fn set_current_directory_w(path_name: *const u16) -> i32 {
    let Some(raw) = (unsafe { utf16_to_string(path_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let norm = raw.replace('\\', "/");
    match std::env::set_current_dir(&norm) {
        Ok(()) => 1,
        Err(_) => {
            set_last_error(ERROR_FILE_NOT_FOUND);
            0
        }
    }
}

unsafe extern "win64" fn set_current_directory_a(path_name: *const c_char) -> i32 {
    let Some(raw) = (unsafe { cstr_to_string(path_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let norm = raw.replace('\\', "/");
    match std::env::set_current_dir(&norm) {
        Ok(()) => 1,
        Err(_) => {
            set_last_error(ERROR_FILE_NOT_FOUND);
            0
        }
    }
}

type TpWorkCallback = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void);
type TpTimerCallback = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void);
type TpWaitCallback = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void, u32);
type TpSimpleCallback = unsafe extern "win64" fn(*mut c_void, *mut c_void);

struct ThreadPool {
    queue: Arc<(Mutex<VecDeque<Box<dyn FnOnce() + Send>>>, Condvar)>,
}

impl ThreadPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<ThreadPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let queue = Arc::new((
                Mutex::new(VecDeque::<Box<dyn FnOnce() + Send>>::new()),
                Condvar::new(),
            ));
            let workers = (online_cpu_count() as usize).clamp(2, 8);
            for i in 0..workers {
                let q = Arc::clone(&queue);
                let _ = std::thread::Builder::new()
                    .name(format!("win32-tp-{i}"))
                    .spawn(move || {
                        let _ = larp_loader::linux::teb::init_thread_teb();
                        loop {
                            let task = {
                                let (lock, cv) = &*q;
                                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                                while guard.is_empty() {
                                    guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                                }
                                guard.pop_front()
                            };
                            if let Some(job) = task {
                                job();
                            }
                        }
                    });
            }
            ThreadPool { queue }
        })
    }

    fn submit(&self, job: Box<dyn FnOnce() + Send>) {
        let (lock, cv) = &*self.queue;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.push_back(job);
        cv.notify_one();
    }
}

struct TpWork {
    callback: TpWorkCallback,
    context: usize,
    state: Mutex<(usize, usize)>,
    cv: Condvar,
}

struct TpTimerInner {
    due: Option<Instant>,
    period_ms: u32,
    running: usize,
    closed: bool,
}

struct TpTimer {
    callback: TpTimerCallback,
    context: usize,
    state: Mutex<TpTimerInner>,
    cv: Condvar,
}

struct TpWait {
    callback: TpWaitCallback,
    context: usize,
    active: AtomicBool,
    running: AtomicI32,
}

struct TimerScheduler {
    timers: Arc<(Mutex<Vec<Weak<TpTimer>>>, Condvar)>,
}

impl TimerScheduler {
    fn global() -> &'static Self {
        static SCHED: OnceLock<TimerScheduler> = OnceLock::new();
        SCHED.get_or_init(|| {
            let timers = Arc::new((Mutex::new(Vec::<Weak<TpTimer>>::new()), Condvar::new()));
            let shared = Arc::clone(&timers);
            let _ = std::thread::Builder::new()
                .name("win32-tp-timer".to_owned())
                .spawn(move || {
                    loop {
                        let now = Instant::now();
                        let mut next_due: Option<Instant> = None;
                        let mut to_fire: Vec<Arc<TpTimer>> = Vec::new();
                        {
                            let (lock, cv) = &*shared;
                            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                            guard.retain(|w| w.strong_count() > 0);
                            for weak in guard.iter() {
                                if let Some(t) = weak.upgrade() {
                                    let mut st = t.state.lock().unwrap_or_else(|e| e.into_inner());
                                    if st.closed {
                                        continue;
                                    }
                                    if let Some(due) = st.due {
                                        if due <= now {
                                            st.running += 1;
                                            if st.period_ms > 0 {
                                                st.due = Some(
                                                    now + Duration::from_millis(
                                                        st.period_ms as u64,
                                                    ),
                                                );
                                            } else {
                                                st.due = None;
                                            }
                                            to_fire.push(Arc::clone(&t));
                                        } else {
                                            next_due = Some(match next_due {
                                                Some(prev) => prev.min(due),
                                                None => due,
                                            });
                                        }
                                    }
                                }
                            }
                            if to_fire.is_empty() {
                                match next_due {
                                    Some(deadline) => {
                                        let wait =
                                            deadline.saturating_duration_since(Instant::now());
                                        let _ = cv.wait_timeout(
                                            guard,
                                            wait.max(Duration::from_millis(1)),
                                        );
                                    }
                                    None => {
                                        drop(cv.wait(guard));
                                    }
                                }
                                continue;
                            }
                        }
                        for timer in to_fire {
                            let ptr = Arc::as_ptr(&timer) as usize;
                            let cb = timer.callback;
                            let ctx = timer.context;
                            ThreadPool::global().submit(Box::new(move || {
                                unsafe {
                                    cb(std::ptr::null_mut(), ctx as *mut c_void, ptr as *mut c_void)
                                };
                                let mut st = timer.state.lock().unwrap_or_else(|e| e.into_inner());
                                st.running = st.running.saturating_sub(1);
                                if st.running == 0 {
                                    timer.cv.notify_all();
                                }
                            }));
                        }
                    }
                });
            TimerScheduler { timers }
        })
    }

    fn register(&self, timer: &Arc<TpTimer>) {
        let (lock, cv) = &*self.timers;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(Arc::downgrade(timer));
        cv.notify_one();
    }

    fn wake(&self) {
        let (lock, cv) = &*self.timers;
        let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        cv.notify_one();
    }
}

unsafe extern "win64" fn create_threadpool_work(
    callback: Option<TpWorkCallback>,
    context: *mut c_void,
    _env: *mut c_void,
) -> *mut c_void {
    let Some(cb) = callback else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    let work = Arc::new(TpWork {
        callback: cb,
        context: context as usize,
        state: Mutex::new((0, 0)),
        cv: Condvar::new(),
    });
    Arc::into_raw(work) as *mut c_void
}

unsafe extern "win64" fn submit_threadpool_work(work_ptr: *mut c_void) {
    if work_ptr.is_null() {
        return;
    }
    let work = unsafe {
        Arc::increment_strong_count(work_ptr as *const TpWork);
        Arc::from_raw(work_ptr as *const TpWork)
    };
    {
        let mut st = work.state.lock().unwrap_or_else(|e| e.into_inner());
        st.0 += 1;
    }
    let raw_ptr = work_ptr as usize;
    ThreadPool::global().submit(Box::new(move || {
        {
            let mut st = work.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.0 == 0 {
                return;
            }
            st.0 -= 1;
            st.1 += 1;
        }
        unsafe {
            (work.callback)(
                std::ptr::null_mut(),
                work.context as *mut c_void,
                raw_ptr as *mut c_void,
            )
        };
        let mut st = work.state.lock().unwrap_or_else(|e| e.into_inner());
        st.1 = st.1.saturating_sub(1);
        if st.0 == 0 && st.1 == 0 {
            work.cv.notify_all();
        }
    }));
}

unsafe extern "win64" fn wait_for_threadpool_work_callbacks(
    work_ptr: *mut c_void,
    cancel_pending: i32,
) {
    if work_ptr.is_null() {
        return;
    }
    let work = unsafe { &*(work_ptr as *const TpWork) };
    let mut st = work.state.lock().unwrap_or_else(|e| e.into_inner());
    if cancel_pending != 0 {
        st.0 = 0;
    }
    while st.0 > 0 || st.1 > 0 {
        st = work.cv.wait(st).unwrap_or_else(|e| e.into_inner());
    }
}

unsafe extern "win64" fn close_threadpool_work(work_ptr: *mut c_void) {
    if !work_ptr.is_null() {
        unsafe { drop(Arc::from_raw(work_ptr as *const TpWork)) };
    }
}

unsafe extern "win64" fn create_threadpool_timer(
    callback: Option<TpTimerCallback>,
    context: *mut c_void,
    _env: *mut c_void,
) -> *mut c_void {
    let Some(cb) = callback else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    let timer = Arc::new(TpTimer {
        callback: cb,
        context: context as usize,
        state: Mutex::new(TpTimerInner {
            due: None,
            period_ms: 0,
            running: 0,
            closed: false,
        }),
        cv: Condvar::new(),
    });
    TimerScheduler::global().register(&timer);
    Arc::into_raw(timer) as *mut c_void
}

unsafe extern "win64" fn set_threadpool_timer(
    timer_ptr: *mut c_void,
    due_time: *const FileTime,
    ms_period: u32,
    _ms_window_length: u32,
) {
    if timer_ptr.is_null() {
        return;
    }
    let timer = unsafe { &*(timer_ptr as *const TpTimer) };
    let deadline = if due_time.is_null() {
        None
    } else {
        let ft = unsafe { *due_time };
        let raw = (((ft.high_date_time as u64) << 32) | (ft.low_date_time as u64)) as i64;
        if raw < 0 {
            let rel_100ns = raw.unsigned_abs();
            Some(Instant::now() + Duration::from_nanos(rel_100ns.saturating_mul(100)))
        } else if raw == 0 {
            Some(Instant::now())
        } else {
            let (secs, nanos) = filetime_to_unix(ft);
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default();
            let target_ns = (secs as i128) * 1_000_000_000 + (nanos as i128);
            let now_ns = now.as_nanos() as i128;
            let delta = (target_ns - now_ns).max(0) as u64;
            Some(Instant::now() + Duration::from_nanos(delta))
        }
    };
    {
        let mut st = timer.state.lock().unwrap_or_else(|e| e.into_inner());
        st.due = deadline;
        st.period_ms = ms_period;
    }
    TimerScheduler::global().wake();
}

unsafe extern "win64" fn is_threadpool_timer_set(timer_ptr: *mut c_void) -> i32 {
    if timer_ptr.is_null() {
        return 0;
    }
    let timer = unsafe { &*(timer_ptr as *const TpTimer) };
    let st = timer.state.lock().unwrap_or_else(|e| e.into_inner());
    i32::from(st.due.is_some())
}

unsafe extern "win64" fn wait_for_threadpool_timer_callbacks(
    timer_ptr: *mut c_void,
    cancel_pending: i32,
) {
    if timer_ptr.is_null() {
        return;
    }
    let timer = unsafe { &*(timer_ptr as *const TpTimer) };
    let mut st = timer.state.lock().unwrap_or_else(|e| e.into_inner());
    if cancel_pending != 0 {
        st.due = None;
        st.period_ms = 0;
    }
    while st.running > 0 {
        st = timer.cv.wait(st).unwrap_or_else(|e| e.into_inner());
    }
}

unsafe extern "win64" fn close_threadpool_timer(timer_ptr: *mut c_void) {
    if timer_ptr.is_null() {
        return;
    }
    let timer = unsafe { Arc::from_raw(timer_ptr as *const TpTimer) };
    {
        let mut st = timer.state.lock().unwrap_or_else(|e| e.into_inner());
        st.closed = true;
        st.due = None;
    }
    TimerScheduler::global().wake();
}

unsafe extern "win64" fn create_threadpool_wait(
    callback: Option<TpWaitCallback>,
    context: *mut c_void,
    _env: *mut c_void,
) -> *mut c_void {
    let Some(cb) = callback else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    let w = Arc::new(TpWait {
        callback: cb,
        context: context as usize,
        active: AtomicBool::new(false),
        running: AtomicI32::new(0),
    });
    Arc::into_raw(w) as *mut c_void
}

unsafe extern "win64" fn set_threadpool_wait(
    wait_ptr: *mut c_void,
    handle: *mut c_void,
    timeout: *const FileTime,
) {
    if wait_ptr.is_null() {
        return;
    }
    let w = unsafe {
        Arc::increment_strong_count(wait_ptr as *const TpWait);
        Arc::from_raw(wait_ptr as *const TpWait)
    };
    if handle.is_null() {
        w.active.store(false, Ordering::Release);
        return;
    }
    let timeout_ms = if timeout.is_null() {
        handles::INFINITE
    } else {
        let ft = unsafe { *timeout };
        let raw = (((ft.high_date_time as u64) << 32) | (ft.low_date_time as u64)) as i64;
        if raw < 0 {
            (raw.unsigned_abs() / 10_000).min(u32::MAX as u64) as u32
        } else if raw == 0 {
            0
        } else {
            let (secs, nanos) = filetime_to_unix(ft);
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default();
            let target_ns = (secs as i128) * 1_000_000_000 + (nanos as i128);
            let delta_ms = ((target_ns - now.as_nanos() as i128).max(0) / 1_000_000) as u64;
            delta_ms.min(u32::MAX as u64) as u32
        }
    };
    w.active.store(true, Ordering::Release);
    w.running.fetch_add(1, Ordering::AcqRel);
    let raw_wait = wait_ptr as usize;
    let raw_handle = handle as usize;
    ThreadPool::global().submit(Box::new(move || {
        let res = handles::wait_single(raw_handle, timeout_ms, false);
        if w.active.swap(false, Ordering::AcqRel) {
            unsafe {
                (w.callback)(
                    std::ptr::null_mut(),
                    w.context as *mut c_void,
                    raw_wait as *mut c_void,
                    res,
                )
            };
        }
        w.running.fetch_sub(1, Ordering::AcqRel);
    }));
}

unsafe extern "win64" fn wait_for_threadpool_wait_callbacks(
    wait_ptr: *mut c_void,
    cancel_pending: i32,
) {
    if wait_ptr.is_null() {
        return;
    }
    let w = unsafe { &*(wait_ptr as *const TpWait) };
    if cancel_pending != 0 {
        w.active.store(false, Ordering::Release);
    }
    while w.running.load(Ordering::Acquire) > 0 {
        std::thread::yield_now();
    }
}

unsafe extern "win64" fn close_threadpool_wait(wait_ptr: *mut c_void) {
    if !wait_ptr.is_null() {
        let w = unsafe { Arc::from_raw(wait_ptr as *const TpWait) };
        w.active.store(false, Ordering::Release);
        drop(w);
    }
}

unsafe extern "win64" fn try_submit_threadpool_callback(
    callback: Option<TpSimpleCallback>,
    context: *mut c_void,
    _env: *mut c_void,
) -> i32 {
    let Some(cb) = callback else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let ctx = context as usize;
    ThreadPool::global().submit(Box::new(move || {
        unsafe { cb(std::ptr::null_mut(), ctx as *mut c_void) };
    }));
    1
}

unsafe extern "win64" fn callback_may_run_long(_instance: *mut c_void) -> i32 {
    1
}

unsafe extern "win64" fn disassociate_current_thread_from_callback(_instance: *mut c_void) {}

pub fn resolve(name: &str) -> Option<usize> {
    let addr: usize = match name {
        "CallbackMayRunLong" => callback_may_run_long as *const () as usize,
        "CloseThreadpoolTimer" => close_threadpool_timer as *const () as usize,
        "CloseThreadpoolWait" => close_threadpool_wait as *const () as usize,
        "CloseThreadpoolWork" => close_threadpool_work as *const () as usize,
        "CreateThread" => create_thread as *const () as usize,
        "CreateThreadpoolTimer" => create_threadpool_timer as *const () as usize,
        "CreateThreadpoolWait" => create_threadpool_wait as *const () as usize,
        "CreateThreadpoolWork" => create_threadpool_work as *const () as usize,
        "DisassociateCurrentThreadFromCallback" => {
            disassociate_current_thread_from_callback as *const () as usize
        }
        "ExitProcess" => exit_process as *const () as usize,
        "ExitThread" => exit_thread as *const () as usize,
        "FlsAlloc" => win_fls_alloc as *const () as usize,
        "FlsFree" => win_fls_free as *const () as usize,
        "FlsGetValue" => win_fls_get_value as *const () as usize,
        "FlsSetValue" => win_fls_set_value as *const () as usize,
        "FreeEnvironmentStringsW" => free_environment_strings_w as *const () as usize,
        "GetCommandLineA" => get_command_line_a as *const () as usize,
        "GetCommandLineW" => get_command_line_w as *const () as usize,
        "GetCurrentDirectoryA" => get_current_directory_a as *const () as usize,
        "GetCurrentDirectoryW" => get_current_directory_w as *const () as usize,
        "GetCurrentProcess" => get_current_process as *const () as usize,
        "GetCurrentProcessId" => get_current_process_id as *const () as usize,
        "GetCurrentProcessorNumber" => get_current_processor_number as *const () as usize,
        "GetCurrentProcessorNumberEx" => get_current_processor_number_ex as *const () as usize,
        "GetCurrentThread" => get_current_thread as *const () as usize,
        "GetCurrentThreadId" => get_current_thread_id as *const () as usize,
        "GetCurrentThreadStackLimits" => get_current_thread_stack_limits as *const () as usize,
        "GetEnvironmentStringsW" => get_environment_strings_w as *const () as usize,
        "GetEnvironmentVariableA" => get_environment_variable_a as *const () as usize,
        "GetEnvironmentVariableW" => get_environment_variable_w as *const () as usize,
        "GetExitCodeProcess" => get_exit_code_process as *const () as usize,
        "GetExitCodeThread" => get_exit_code_thread as *const () as usize,
        "GetLogicalProcessorInformationEx" => {
            get_logical_processor_information_ex as *const () as usize
        }
        "GetProcessAffinityMask" => get_process_affinity_mask as *const () as usize,
        "GetProcessId" => get_process_id as *const () as usize,
        "GetStartupInfoA" => get_startup_info_a as *const () as usize,
        "GetStartupInfoW" => get_startup_info_w as *const () as usize,
        "GetThreadDescription" => get_thread_description as *const () as usize,
        "GetThreadGroupAffinity" => get_thread_group_affinity as *const () as usize,
        "GetThreadId" => get_thread_id as *const () as usize,
        "GetThreadPriority" => get_thread_priority as *const () as usize,
        "IsProcessorFeaturePresent" => is_processor_feature_present as *const () as usize,
        "IsThreadpoolTimerSet" => is_threadpool_timer_set as *const () as usize,
        "OpenThread" => open_thread as *const () as usize,
        "ResumeThread" => resume_thread as *const () as usize,
        "SetCurrentDirectoryA" => set_current_directory_a as *const () as usize,
        "SetCurrentDirectoryW" => set_current_directory_w as *const () as usize,
        "SetEnvironmentVariableA" => set_environment_variable_a as *const () as usize,
        "SetEnvironmentVariableW" => set_environment_variable_w as *const () as usize,
        "SetProcessPriorityBoost" => set_process_priority_boost as *const () as usize,
        "SetThreadAffinityMask" => set_thread_affinity_mask as *const () as usize,
        "SetThreadDescription" => set_thread_description as *const () as usize,
        "SetThreadGroupAffinity" => set_thread_group_affinity as *const () as usize,
        "SetThreadIdealProcessor" => set_thread_ideal_processor as *const () as usize,
        "SetThreadIdealProcessorEx" => set_thread_ideal_processor_ex as *const () as usize,
        "SetThreadPriority" => set_thread_priority as *const () as usize,
        "SetThreadpoolTimer" => set_threadpool_timer as *const () as usize,
        "SetThreadpoolWait" => set_threadpool_wait as *const () as usize,
        "SubmitThreadpoolWork" => submit_threadpool_work as *const () as usize,
        "SuspendThread" => suspend_thread as *const () as usize,
        "SwitchToThread" => switch_to_thread as *const () as usize,
        "TerminateProcess" => terminate_process as *const () as usize,
        "TerminateThread" => terminate_thread as *const () as usize,
        "TlsAlloc" => win_tls_alloc as *const () as usize,
        "TlsFree" => win_tls_free as *const () as usize,
        "TlsGetValue" => win_tls_get_value as *const () as usize,
        "TlsSetValue" => win_tls_set_value as *const () as usize,
        "TrySubmitThreadpoolCallback" => try_submit_threadpool_callback as *const () as usize,
        "WaitForThreadpoolTimerCallbacks" => {
            wait_for_threadpool_timer_callbacks as *const () as usize
        }
        "WaitForThreadpoolWaitCallbacks" => {
            wait_for_threadpool_wait_callbacks as *const () as usize
        }
        "WaitForThreadpoolWorkCallbacks" => {
            wait_for_threadpool_work_callbacks as *const () as usize
        }
        _ => return None,
    };
    Some(addr)
}

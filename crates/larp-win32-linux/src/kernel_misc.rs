use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use larp_loader::linux::mmap::{
    find_loaded_image_by_name, find_loaded_image_containing, lookup_export, main_exe_base,
};
use larp_loader::linux::seh::{
    rtl_add_function_table, rtl_capture_context, rtl_capture_stack_back_trace,
    rtl_delete_function_table, rtl_lookup_function_entry, rtl_pc_to_file_header,
    rtl_raise_exception, rtl_restore_context, rtl_unwind_ex, rtl_virtual_unwind,
};
use larp_loader::linux::signal::{
    VehHandler, add_vectored_exception_handler, remove_vectored_exception_handler,
    set_unhandled_exception_filter,
};
use larp_loader::linux::teb::{get_last_error, peb_ptr, set_last_error};

use crate::kernel_fs::{FileTime, filetime_to_unix, unix_to_filetime};
use crate::kernel_thread::{
    get_logical_processor_information_ex, is_processor_feature_present, query_topology,
    win_fls_alloc, win_fls_free, win_fls_get_value, win_fls_set_value,
};

const ERROR_SUCCESS: u32 = 0;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_MOD_NOT_FOUND: u32 = 126;
const ERROR_PROC_NOT_FOUND: u32 = 127;

const QPC_FREQ: i64 = 10_000_000;
const FORMAT_MESSAGE_ALLOCATE_BUFFER: u32 = 0x0000_0100;
const LCMAP_LOWERCASE: u32 = 0x0000_0100;
const LCMAP_UPPERCASE: u32 = 0x0000_0200;
const NORM_IGNORECASE: u32 = 0x0000_0001;

const SHIM_MODULE_BASE: usize = 0x7FFF_0000_0000;
const SHIM_MODULE_STEP: usize = 0x1000;

static SHIM_MODULES: LazyLock<Mutex<Vec<String>>> = LazyLock::new(|| Mutex::new(Vec::new()));
static APP_NOTIFY_SEQ: AtomicUsize = AtomicUsize::new(1);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SystemTime {
    pub year: u16,
    pub month: u16,
    pub day_of_week: u16,
    pub day: u16,
    pub hour: u16,
    pub minute: u16,
    pub second: u16,
    pub milliseconds: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TimeZoneInformation {
    bias: i32,
    standard_name: [u16; 32],
    standard_date: SystemTime,
    standard_bias: i32,
    daylight_name: [u16; 32],
    daylight_date: SystemTime,
    daylight_bias: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DynamicTimeZoneInformation {
    bias: i32,
    standard_name: [u16; 32],
    standard_date: SystemTime,
    standard_bias: i32,
    daylight_name: [u16; 32],
    daylight_date: SystemTime,
    daylight_bias: i32,
    time_zone_key_name: [u16; 128],
    dynamic_daylight_time_disabled: u8,
    _pad: [u8; 3],
}

#[repr(C)]
struct SystemInfo {
    processor_architecture: u16,
    reserved: u16,
    page_size: u32,
    min_application_address: *mut c_void,
    max_application_address: *mut c_void,
    active_processor_mask: usize,
    number_of_processors: u32,
    processor_type: u32,
    allocation_granularity: u32,
    processor_level: u16,
    processor_revision: u16,
}

#[repr(C)]
struct MemoryStatusEx {
    length: u32,
    memory_load: u32,
    total_phys: u64,
    avail_phys: u64,
    total_page_file: u64,
    avail_page_file: u64,
    total_virtual: u64,
    avail_virtual: u64,
    avail_extended_virtual: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LogicalProcessorInfo {
    processor_mask: usize,
    relationship: u32,
    _pad: u32,
    data: [u8; 16],
}

#[repr(C)]
struct ExceptionRecord {
    exception_code: u32,
    exception_flags: u32,
    exception_record: *mut c_void,
    exception_address: *mut c_void,
    number_parameters: u32,
    _pad: u32,
    exception_information: [usize; 15],
}

#[repr(C)]
struct OsVersionInfoW {
    os_version_info_size: u32,
    major_version: u32,
    minor_version: u32,
    build_number: u32,
    platform_id: u32,
    csd_version: [u16; 128],
}

#[repr(C)]
struct OsVersionInfoA {
    os_version_info_size: u32,
    major_version: u32,
    minor_version: u32,
    build_number: u32,
    platform_id: u32,
    csd_version: [u8; 128],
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

unsafe fn utf16_n_to_string(ptr: *const u16, count: i32) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    if count < 0 {
        return unsafe { utf16_to_string(ptr) };
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr, count as usize) };
    Some(String::from_utf16_lossy(slice))
}

unsafe fn cstr_to_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    unsafe { Some(CStr::from_ptr(ptr).to_string_lossy().into_owned()) }
}

fn write_utf16_str(dst: *mut u16, cap: usize, s: &str) -> usize {
    let units: Vec<u16> = s.encode_utf16().collect();
    if dst.is_null() || cap == 0 {
        return units.len() + 1;
    }
    let n = units.len().min(cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), dst, n);
        *dst.add(n) = 0;
    }
    n
}

fn write_utf16_fixed<const N: usize>(dst: &mut [u16; N], s: &str) {
    dst.fill(0);
    for (slot, unit) in dst.iter_mut().take(N - 1).zip(s.encode_utf16()) {
        *slot = unit;
    }
}

fn online_cpu_count() -> u32 {
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    if n > 0 { n as u32 } else { 1 }
}

fn pointer_cookie() -> usize {
    static COOKIE: OnceLock<usize> = OnceLock::new();
    *COOKIE.get_or_init(|| {
        let mut val = 0x9E37_79B9_7F4A_7C15usize;
        unsafe {
            let _ = libc::getrandom(
                (&mut val as *mut usize).cast(),
                std::mem::size_of::<usize>(),
                0,
            );
        }
        val
    })
}

fn tm_to_system_time(tm: &libc::tm, millis: u16) -> SystemTime {
    SystemTime {
        year: (tm.tm_year + 1900) as u16,
        month: (tm.tm_mon + 1) as u16,
        day_of_week: tm.tm_wday as u16,
        day: tm.tm_mday as u16,
        hour: tm.tm_hour as u16,
        minute: tm.tm_min as u16,
        second: tm.tm_sec.min(59) as u16,
        milliseconds: millis,
    }
}

fn clock_realtime() -> (i64, i64) {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut ts) };
    (ts.tv_sec, ts.tv_nsec)
}

fn clock_monotonic() -> (i64, i64) {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    (ts.tv_sec, ts.tv_nsec)
}

fn is_known_shim_dll(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let base = lower.rsplit(['/', '\\']).next().unwrap_or(&lower);
    let stem = base.strip_suffix(".dll").unwrap_or(base);
    matches!(
        stem,
        "kernel32"
            | "kernelbase"
            | "ntdll"
            | "ucrtbase"
            | "vcruntime140"
            | "vcruntime140_1"
            | "msvcp140"
            | "user32"
            | "ole32"
            | "advapi32"
            | "ws2_32"
            | "winhttp"
            | "bcrypt"
            | "crypt32"
            | "xaudio2_9"
            | "mfplat"
            | "mfreadwrite"
    ) || stem.starts_with("api-ms-win-")
        || stem.starts_with("ext-ms-win-")
        || stem.starts_with("msvcp140_")
}

fn shim_handle_for_dll(name: &str) -> *mut c_void {
    let lower = name.to_ascii_lowercase();
    let base = lower
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(&lower)
        .to_owned();
    let mut list = SHIM_MODULES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(idx) = list.iter().position(|n| n == &base) {
        return (SHIM_MODULE_BASE + (idx + 1) * SHIM_MODULE_STEP) as *mut c_void;
    }
    list.push(base);
    (SHIM_MODULE_BASE + list.len() * SHIM_MODULE_STEP) as *mut c_void
}

fn shim_dll_for_handle(h: *mut c_void) -> Option<String> {
    let addr = h as usize;
    if addr <= SHIM_MODULE_BASE || (addr - SHIM_MODULE_BASE) % SHIM_MODULE_STEP != 0 {
        return None;
    }
    let idx = (addr - SHIM_MODULE_BASE) / SHIM_MODULE_STEP - 1;
    let list = SHIM_MODULES.lock().unwrap_or_else(|e| e.into_inner());
    list.get(idx).cloned()
}

fn module_handle_by_name(name: &str) -> *mut c_void {
    let clean = name.rsplit(['/', '\\']).next().unwrap_or(name);
    if let Some((base, _)) = find_loaded_image_by_name(clean) {
        return base as *mut c_void;
    }
    if is_known_shim_dll(clean) {
        return shim_handle_for_dll(clean);
    }
    set_last_error(ERROR_MOD_NOT_FOUND);
    std::ptr::null_mut()
}

unsafe extern "win64" fn win_get_last_error() -> u32 {
    get_last_error()
}

unsafe extern "win64" fn win_set_last_error(code: u32) {
    set_last_error(code);
}

unsafe extern "win64" fn is_debugger_present() -> i32 {
    let peb = peb_ptr();
    if peb.is_null() {
        0
    } else {
        i32::from(unsafe { (*peb).being_debugged != 0 })
    }
}

unsafe extern "win64" fn debug_break() {
    unsafe { std::arch::asm!("int3", options(nomem, nostack)) };
}

unsafe extern "win64" fn output_debug_string_a(s: *const c_char) {
    if let Some(msg) = unsafe { cstr_to_string(s) } {
        tracing::debug!(target: "win32::debug", "{}", msg.trim_end_matches(['\r', '\n']));
    }
}

unsafe extern "win64" fn output_debug_string_w(s: *const u16) {
    if let Some(msg) = unsafe { utf16_to_string(s) } {
        tracing::debug!(target: "win32::debug", "{}", msg.trim_end_matches(['\r', '\n']));
    }
}

unsafe extern "win64" fn raise_exception(code: u32, flags: u32, num_args: u32, args: *const usize) {
    // MS_VC_EXCEPTION (SetThreadName) is a debugger notification always swallowed by __except.
    if code == 0x406D_1388 {
        if !args.is_null() && num_args >= 2 {
            let ty = unsafe { *args } as u32;
            let name_ptr = unsafe { *args.add(1) } as *const c_char;
            if ty == 0x1000
                && let Some(name) = unsafe { cstr_to_string(name_ptr) }
            {
                tracing::debug!(target: "win32::thread", name = %name, "SetThreadName via MS_VC_EXCEPTION");
            }
        }
        return;
    }
    let count = (num_args as usize).min(15);
    let mut info = [0usize; 15];
    if !args.is_null() && count > 0 {
        unsafe { std::ptr::copy_nonoverlapping(args, info.as_mut_ptr(), count) };
    }
    let mut record = ExceptionRecord {
        exception_code: code,
        exception_flags: flags,
        exception_record: std::ptr::null_mut(),
        exception_address: std::ptr::null_mut(),
        number_parameters: count as u32,
        _pad: 0,
        exception_information: info,
    };
    unsafe { rtl_raise_exception((&mut record as *mut ExceptionRecord).cast()) };
}

unsafe extern "win64" fn raise_fail_fast_exception(
    _record: *const c_void,
    _context: *const c_void,
    _flags: u32,
) -> ! {
    unsafe { libc::_exit(1) }
}

unsafe extern "win64" fn unhandled_exception_filter(_exception_pointers: *mut c_void) -> i32 {
    0
}

unsafe extern "win64" fn win_set_unhandled_exception_filter(
    filter: Option<VehHandler>,
) -> Option<VehHandler> {
    set_unhandled_exception_filter(filter)
}

unsafe extern "win64" fn win_add_vectored_exception_handler(
    first: u32,
    handler: Option<VehHandler>,
) -> *mut c_void {
    let Some(h) = handler else {
        return std::ptr::null_mut();
    };
    add_vectored_exception_handler(first, h)
}

unsafe extern "win64" fn win_remove_vectored_exception_handler(handle: *mut c_void) -> u32 {
    u32::from(remove_vectored_exception_handler(handle))
}

unsafe extern "win64" fn win_rtl_lookup_function_entry(
    control_pc: u64,
    image_base: *mut u64,
    history_table: *mut c_void,
) -> *const c_void {
    unsafe { rtl_lookup_function_entry(control_pc, image_base, history_table).cast() }
}

unsafe extern "win64" fn win_rtl_pc_to_file_header(
    pc_value: *const c_void,
    base_of_image: *mut *mut c_void,
) -> *mut c_void {
    unsafe { rtl_pc_to_file_header(pc_value, base_of_image) }
}

unsafe extern "win64" fn win_rtl_virtual_unwind(
    handler_type: u32,
    image_base: u64,
    control_pc: u64,
    function_entry: *const c_void,
    context_record: *mut c_void,
    handler_data: *mut *mut c_void,
    establisher_frame: *mut u64,
    context_pointers: *mut c_void,
) -> *mut c_void {
    unsafe {
        rtl_virtual_unwind(
            handler_type,
            image_base,
            control_pc,
            function_entry.cast(),
            context_record.cast(),
            handler_data,
            establisher_frame,
            context_pointers,
        )
    }
}

unsafe extern "win64" fn win_rtl_capture_context(context_record: *mut c_void) {
    unsafe { rtl_capture_context(context_record.cast()) };
}

unsafe extern "win64" fn win_rtl_restore_context(
    context_record: *mut c_void,
    exception_record: *mut c_void,
) {
    unsafe { rtl_restore_context(context_record.cast(), exception_record.cast()) };
}

unsafe extern "win64" fn win_rtl_raise_exception(exception_record: *mut c_void) {
    unsafe { rtl_raise_exception(exception_record.cast()) };
}

unsafe extern "win64" fn win_rtl_unwind_ex(
    target_frame: *mut c_void,
    target_ip: *mut c_void,
    exception_record: *mut c_void,
    return_value: *mut c_void,
    context_record: *mut c_void,
    history_table: *mut c_void,
) {
    unsafe {
        rtl_unwind_ex(
            target_frame,
            target_ip,
            exception_record.cast(),
            return_value,
            context_record.cast(),
            history_table,
        )
    };
}

unsafe extern "win64" fn win_rtl_capture_stack_back_trace(
    frames_to_skip: u32,
    frames_to_capture: u32,
    back_trace: *mut *mut c_void,
    back_trace_hash: *mut u32,
) -> u16 {
    unsafe {
        rtl_capture_stack_back_trace(
            frames_to_skip,
            frames_to_capture,
            back_trace,
            back_trace_hash,
        )
    }
}

unsafe extern "win64" fn win_rtl_add_function_table(
    function_table: *const c_void,
    entry_count: u32,
    base_address: u64,
) -> u8 {
    u8::from(unsafe { rtl_add_function_table(function_table.cast(), entry_count, base_address) })
}

unsafe extern "win64" fn win_rtl_delete_function_table(function_table: *const c_void) -> u8 {
    u8::from(unsafe { rtl_delete_function_table(function_table.cast()) })
}

unsafe extern "win64" fn query_performance_counter(counter: *mut i64) -> i32 {
    if counter.is_null() {
        return 0;
    }
    let (sec, nsec) = clock_monotonic();
    unsafe { *counter = sec.saturating_mul(QPC_FREQ).saturating_add(nsec / 100) };
    1
}

unsafe extern "win64" fn query_performance_frequency(freq: *mut i64) -> i32 {
    if freq.is_null() {
        return 0;
    }
    unsafe { *freq = QPC_FREQ };
    1
}

unsafe extern "win64" fn get_tick_count64() -> u64 {
    let (sec, nsec) = clock_monotonic();
    (sec as u64)
        .saturating_mul(1_000)
        .saturating_add((nsec as u64) / 1_000_000)
}

unsafe extern "win64" fn get_tick_count() -> u32 {
    (unsafe { get_tick_count64() }) as u32
}

unsafe extern "win64" fn get_system_time(st: *mut SystemTime) {
    if st.is_null() {
        return;
    }
    let (sec, nsec) = clock_realtime();
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::gmtime_r(&sec, &mut tm) };
    unsafe { *st = tm_to_system_time(&tm, (nsec / 1_000_000) as u16) };
}

unsafe extern "win64" fn get_local_time(st: *mut SystemTime) {
    if st.is_null() {
        return;
    }
    let (sec, nsec) = clock_realtime();
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&sec, &mut tm) };
    unsafe { *st = tm_to_system_time(&tm, (nsec / 1_000_000) as u16) };
}

unsafe extern "win64" fn get_system_time_as_file_time(ft: *mut FileTime) {
    if ft.is_null() {
        return;
    }
    let (sec, nsec) = clock_realtime();
    unsafe { *ft = unix_to_filetime(sec, nsec) };
}

unsafe extern "win64" fn file_time_to_system_time(ft: *const FileTime, st: *mut SystemTime) -> i32 {
    if ft.is_null() || st.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let (sec, nsec) = filetime_to_unix(unsafe { *ft });
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    if unsafe { libc::gmtime_r(&sec, &mut tm) }.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { *st = tm_to_system_time(&tm, (nsec / 1_000_000) as u16) };
    1
}

unsafe extern "win64" fn system_time_to_file_time(st: *const SystemTime, ft: *mut FileTime) -> i32 {
    if st.is_null() || ft.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let s = unsafe { *st };
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    tm.tm_year = (s.year as i32) - 1900;
    tm.tm_mon = (s.month as i32) - 1;
    tm.tm_mday = s.day as i32;
    tm.tm_hour = s.hour as i32;
    tm.tm_min = s.minute as i32;
    tm.tm_sec = s.second as i32;
    let secs = unsafe { libc::timegm(&mut tm) };
    unsafe { *ft = unix_to_filetime(secs, (s.milliseconds as i64) * 1_000_000) };
    1
}

unsafe extern "win64" fn get_time_zone_information(tzi: *mut TimeZoneInformation) -> u32 {
    if tzi.is_null() {
        return 0xFFFF_FFFF;
    }
    let now = unsafe { libc::time(std::ptr::null_mut()) };
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&now, &mut tm) };
    // Win32 Bias is UTC - local in minutes (opposite sign of POSIX tm_gmtoff).
    let bias_mins = -(tm.tm_gmtoff / 60) as i32;
    let mut out = TimeZoneInformation {
        bias: bias_mins,
        standard_name: [0; 32],
        standard_date: SystemTime::default(),
        standard_bias: 0,
        daylight_name: [0; 32],
        daylight_date: SystemTime::default(),
        daylight_bias: 0,
    };
    write_utf16_fixed(&mut out.standard_name, "UTC");
    write_utf16_fixed(&mut out.daylight_name, "UTC");
    unsafe { *tzi = out };
    if tm.tm_isdst > 0 { 2 } else { 1 }
}

unsafe extern "win64" fn get_time_zone_information_for_year(
    _year: u16,
    _dtzi: *const c_void,
    tzi: *mut TimeZoneInformation,
) -> i32 {
    i32::from(unsafe { get_time_zone_information(tzi) } != 0xFFFF_FFFF)
}

unsafe extern "win64" fn get_dynamic_time_zone_information(
    dtzi: *mut DynamicTimeZoneInformation,
) -> u32 {
    if dtzi.is_null() {
        return 0xFFFF_FFFF;
    }
    let mut tzi = TimeZoneInformation {
        bias: 0,
        standard_name: [0; 32],
        standard_date: SystemTime::default(),
        standard_bias: 0,
        daylight_name: [0; 32],
        daylight_date: SystemTime::default(),
        daylight_bias: 0,
    };
    let rc = unsafe { get_time_zone_information(&mut tzi) };
    let mut out = DynamicTimeZoneInformation {
        bias: tzi.bias,
        standard_name: tzi.standard_name,
        standard_date: tzi.standard_date,
        standard_bias: tzi.standard_bias,
        daylight_name: tzi.daylight_name,
        daylight_date: tzi.daylight_date,
        daylight_bias: tzi.daylight_bias,
        time_zone_key_name: [0; 128],
        dynamic_daylight_time_disabled: 0,
        _pad: [0; 3],
    };
    write_utf16_fixed(&mut out.time_zone_key_name, "UTC");
    unsafe { *dtzi = out };
    rc
}

unsafe extern "win64" fn get_system_info(info: *mut SystemInfo) {
    if info.is_null() {
        return;
    }
    let cpus = online_cpu_count();
    let mask = if cpus >= 64 {
        usize::MAX
    } else {
        (1usize << cpus) - 1
    };
    unsafe {
        *info = SystemInfo {
            processor_architecture: 9,
            reserved: 0,
            page_size: 4096,
            min_application_address: 0x10000usize as *mut c_void,
            max_application_address: 0x0000_7FFF_FFFE_FFFFusize as *mut c_void,
            active_processor_mask: mask,
            number_of_processors: cpus,
            processor_type: 8664,
            allocation_granularity: 65536,
            processor_level: 6,
            processor_revision: 0,
        };
    }
}

unsafe extern "win64" fn get_logical_processor_information(
    buffer: *mut LogicalProcessorInfo,
    return_length: *mut u32,
) -> i32 {
    if return_length.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let (cores, caches) = query_topology();
    let all_mask = cores.iter().fold(0u64, |acc, c| acc | c.mask) as usize;
    let mut recs = Vec::with_capacity(cores.len() + caches.len() + 2);
    for core in &cores {
        let mut data = [0u8; 16];
        data[0] = u8::from(core.mask.count_ones() > 1);
        recs.push(LogicalProcessorInfo {
            processor_mask: core.mask as usize,
            relationship: 0,
            _pad: 0,
            data,
        });
    }
    recs.push(LogicalProcessorInfo {
        processor_mask: all_mask,
        relationship: 1,
        _pad: 0,
        data: [0; 16],
    });
    for cache in &caches {
        let mut data = [0u8; 16];
        data[0] = cache.level;
        data[1] = cache.associativity;
        data[2..4].copy_from_slice(&cache.line_size.to_le_bytes());
        data[4..8].copy_from_slice(&cache.size_bytes.to_le_bytes());
        data[8..12].copy_from_slice(&cache.cache_type.to_le_bytes());
        recs.push(LogicalProcessorInfo {
            processor_mask: cache.mask as usize,
            relationship: 2,
            _pad: 0,
            data,
        });
    }
    recs.push(LogicalProcessorInfo {
        processor_mask: all_mask,
        relationship: 3,
        _pad: 0,
        data: [0; 16],
    });

    let needed = (recs.len() * std::mem::size_of::<LogicalProcessorInfo>()) as u32;
    let avail = unsafe { *return_length };
    unsafe { *return_length = needed };
    if buffer.is_null() || avail < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe { std::ptr::copy_nonoverlapping(recs.as_ptr(), buffer, recs.len()) };
    1
}

unsafe extern "win64" fn global_memory_status_ex(status: *mut MemoryStatusEx) -> i32 {
    if status.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut si: libc::sysinfo = unsafe { std::mem::zeroed() };
    let (total_phys, avail_phys, total_swap, free_swap) = if unsafe { libc::sysinfo(&mut si) } == 0
    {
        let unit = (si.mem_unit as u64).max(1);
        (
            (si.totalram as u64).saturating_mul(unit),
            (si.freeram as u64)
                .saturating_add(si.bufferram as u64)
                .saturating_mul(unit),
            (si.totalswap as u64).saturating_mul(unit),
            (si.freeswap as u64).saturating_mul(unit),
        )
    } else {
        let fallback = 16u64 * 1024 * 1024 * 1024;
        (fallback, fallback / 2, 0, 0)
    };
    let load = if total_phys > 0 {
        (((total_phys.saturating_sub(avail_phys)) * 100) / total_phys).min(100) as u32
    } else {
        50
    };
    let total_virt = 0x0000_7FFF_FFFE_0000u64;
    unsafe {
        (*status).memory_load = load;
        (*status).total_phys = total_phys;
        (*status).avail_phys = avail_phys;
        (*status).total_page_file = total_phys.saturating_add(total_swap);
        (*status).avail_page_file = avail_phys.saturating_add(free_swap);
        (*status).total_virtual = total_virt;
        (*status).avail_virtual = total_virt.saturating_sub(1024 * 1024 * 1024);
        (*status).avail_extended_virtual = 0;
    }
    1
}

unsafe extern "win64" fn get_module_handle_w(module_name: *const u16) -> *mut c_void {
    if module_name.is_null() {
        return main_exe_base() as *mut c_void;
    }
    let Some(name) = (unsafe { utf16_to_string(module_name) }) else {
        return std::ptr::null_mut();
    };
    module_handle_by_name(&name)
}

unsafe extern "win64" fn get_module_handle_a(module_name: *const c_char) -> *mut c_void {
    if module_name.is_null() {
        return main_exe_base() as *mut c_void;
    }
    let Some(name) = (unsafe { cstr_to_string(module_name) }) else {
        return std::ptr::null_mut();
    };
    module_handle_by_name(&name)
}

unsafe extern "win64" fn get_module_handle_ex_w(
    flags: u32,
    module_name: *const u16,
    out_module: *mut *mut c_void,
) -> i32 {
    if out_module.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS = 0x4.
    let h = if (flags & 0x4) != 0 {
        let addr = module_name as usize;
        if let Some((base, _, _)) = find_loaded_image_containing(addr) {
            base as *mut c_void
        } else {
            set_last_error(ERROR_MOD_NOT_FOUND);
            std::ptr::null_mut()
        }
    } else {
        unsafe { get_module_handle_w(module_name) }
    };
    unsafe { *out_module = h };
    i32::from(!h.is_null())
}

unsafe extern "win64" fn get_module_handle_ex_a(
    flags: u32,
    module_name: *const c_char,
    out_module: *mut *mut c_void,
) -> i32 {
    if out_module.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let h = if (flags & 0x4) != 0 {
        let addr = module_name as usize;
        if let Some((base, _, _)) = find_loaded_image_containing(addr) {
            base as *mut c_void
        } else {
            set_last_error(ERROR_MOD_NOT_FOUND);
            std::ptr::null_mut()
        }
    } else {
        unsafe { get_module_handle_a(module_name) }
    };
    unsafe { *out_module = h };
    i32::from(!h.is_null())
}

fn module_path_for_handle(module: *mut c_void) -> Option<String> {
    if module.is_null() || module as usize == main_exe_base() {
        return std::env::current_exe()
            .ok()
            .map(|p| p.to_string_lossy().into_owned())
            .or_else(|| Some("game_scarlett_master.exe".to_owned()));
    }
    if let Some((_, _, name)) = find_loaded_image_containing(module as usize) {
        return Some(name);
    }
    shim_dll_for_handle(module)
}

unsafe extern "win64" fn get_module_file_name_w(
    module: *mut c_void,
    filename: *mut u16,
    size: u32,
) -> u32 {
    if filename.is_null() || size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(path) = module_path_for_handle(module) else {
        set_last_error(ERROR_MOD_NOT_FOUND);
        return 0;
    };
    let units: Vec<u16> = path.encode_utf16().collect();
    let cap = size as usize;
    let n = units.len().min(cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), filename, n);
        *filename.add(n) = 0;
    }
    if units.len() >= cap {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
    } else {
        set_last_error(ERROR_SUCCESS);
    }
    n as u32
}

unsafe extern "win64" fn get_module_file_name_a(
    module: *mut c_void,
    filename: *mut u8,
    size: u32,
) -> u32 {
    if filename.is_null() || size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(path) = module_path_for_handle(module) else {
        set_last_error(ERROR_MOD_NOT_FOUND);
        return 0;
    };
    let bytes = path.as_bytes();
    let cap = size as usize;
    let n = bytes.len().min(cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), filename, n);
        *filename.add(n) = 0;
    }
    if bytes.len() >= cap {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
    } else {
        set_last_error(ERROR_SUCCESS);
    }
    n as u32
}

unsafe extern "win64" fn get_proc_address(
    module: *mut c_void,
    proc_name: *const c_char,
) -> *mut c_void {
    if module.is_null() || proc_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    }
    let raw = proc_name as usize;
    let sym = if raw <= 0xFFFF {
        larp_pe::ImportSymbol::Ordinal(raw as u16)
    } else {
        let Some(name) = (unsafe { cstr_to_string(proc_name) }) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        };
        larp_pe::ImportSymbol::Name { hint: 0, name }
    };

    if let Some(dll) = shim_dll_for_handle(module) {
        if let Some(addr) = crate::resolve(&dll, &sym) {
            return addr as *mut c_void;
        }
        set_last_error(ERROR_PROC_NOT_FOUND);
        return std::ptr::null_mut();
    }

    if let Some((_, _, name)) = find_loaded_image_containing(module as usize)
        && let Some((base, info)) = find_loaded_image_by_name(&name)
        && let Some(addr) = lookup_export(base, &info, &sym)
    {
        return addr as *mut c_void;
    }
    set_last_error(ERROR_PROC_NOT_FOUND);
    std::ptr::null_mut()
}

unsafe extern "win64" fn load_library_w(lib_name: *const u16) -> *mut c_void {
    let Some(name) = (unsafe { utf16_to_string(lib_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    module_handle_by_name(&name)
}

unsafe extern "win64" fn load_library_a(lib_name: *const c_char) -> *mut c_void {
    let Some(name) = (unsafe { cstr_to_string(lib_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    module_handle_by_name(&name)
}

unsafe extern "win64" fn load_library_ex_w(
    lib_name: *const u16,
    _file: *mut c_void,
    _flags: u32,
) -> *mut c_void {
    unsafe { load_library_w(lib_name) }
}

unsafe extern "win64" fn load_library_ex_a(
    lib_name: *const c_char,
    _file: *mut c_void,
    _flags: u32,
) -> *mut c_void {
    unsafe { load_library_a(lib_name) }
}

unsafe extern "win64" fn free_library(_module: *mut c_void) -> i32 {
    1
}

unsafe extern "win64" fn disable_thread_library_calls(_module: *mut c_void) -> i32 {
    1
}

unsafe extern "win64" fn get_user_default_locale_name(locale_name: *mut u16, cch_name: i32) -> i32 {
    let s = "en-US";
    let needed = s.len() as i32 + 1;
    if locale_name.is_null() || cch_name < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    write_utf16_str(locale_name, cch_name as usize, s);
    needed
}

unsafe extern "win64" fn get_user_default_geo_name(geo_name: *mut u16, geo_count: i32) -> i32 {
    let s = "US";
    let needed = s.len() as i32 + 1;
    if geo_name.is_null() || geo_count == 0 {
        return needed;
    }
    if geo_count < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    write_utf16_str(geo_name, geo_count as usize, s);
    needed
}

unsafe extern "win64" fn locale_name_to_lcid(name: *const u16, _flags: u32) -> u32 {
    let Some(s) = (unsafe { utf16_to_string(name) }) else {
        return 0x0409;
    };
    if s.is_empty() { 0x007F } else { 0x0409 }
}

unsafe extern "win64" fn is_valid_locale_name(name: *const u16) -> i32 {
    i32::from(!name.is_null())
}

unsafe extern "win64" fn lc_map_string_ex(
    _locale_name: *const u16,
    map_flags: u32,
    src_str: *const u16,
    cch_src: i32,
    dest_str: *mut u16,
    cch_dest: i32,
    _version_info: *const c_void,
    _reserved: *mut c_void,
    _sort_handle: isize,
) -> i32 {
    let Some(src) = (unsafe { utf16_n_to_string(src_str, cch_src) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let mapped = if (map_flags & LCMAP_LOWERCASE) != 0 {
        src.to_lowercase()
    } else if (map_flags & LCMAP_UPPERCASE) != 0 {
        src.to_uppercase()
    } else {
        src
    };
    let mut units: Vec<u16> = mapped.encode_utf16().collect();
    if cch_src < 0 {
        units.push(0);
    }
    if dest_str.is_null() || cch_dest == 0 {
        return units.len() as i32;
    }
    if (cch_dest as usize) < units.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe { std::ptr::copy_nonoverlapping(units.as_ptr(), dest_str, units.len()) };
    units.len() as i32
}

unsafe extern "win64" fn compare_string_ex(
    _locale_name: *const u16,
    flags: u32,
    str1: *const u16,
    cch1: i32,
    str2: *const u16,
    cch2: i32,
    _version_info: *const c_void,
    _reserved: *mut c_void,
    _param: isize,
) -> i32 {
    let (Some(a), Some(b)) = (unsafe { utf16_n_to_string(str1, cch1) }, unsafe {
        utf16_n_to_string(str2, cch2)
    }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let ord = if (flags & NORM_IGNORECASE) != 0 {
        a.to_lowercase().cmp(&b.to_lowercase())
    } else {
        a.cmp(&b)
    };
    match ord {
        std::cmp::Ordering::Less => 1,
        std::cmp::Ordering::Equal => 2,
        std::cmp::Ordering::Greater => 3,
    }
}

unsafe extern "win64" fn get_locale_info_ex(
    _locale_name: *const u16,
    lc_type: u32,
    lc_data: *mut u16,
    cch_data: i32,
) -> i32 {
    let base_type = lc_type & 0xFFFF;
    let return_number = (lc_type & 0x2000_0000) != 0;
    if return_number {
        let val: u32 = match base_type {
            0x0001 => 0x0409,
            0x000B => 1,
            0x1004 => 1252,
            0x000D => 2,
            _ => 0,
        };
        if lc_data.is_null() || cch_data == 0 {
            return 2;
        }
        if cch_data < 2 {
            set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        unsafe { *(lc_data as *mut u32) = val };
        return 2;
    }
    let val = match base_type {
        0x000E => ".",
        0x000F => ",",
        0x0010 => "3;0",
        0x0014 => "$",
        0x001D => "/",
        0x001E => ":",
        0x001F => "M/d/yyyy",
        0x0020 => "dddd, MMMM d, yyyy",
        0x0059 => "en",
        0x005A => "US",
        0x005C => "en-US",
        0x1003 => "h:mm:ss tt",
        0x1004 => "1252",
        _ => "",
    };
    let needed = val.encode_utf16().count() as i32 + 1;
    if lc_data.is_null() || cch_data == 0 {
        return needed;
    }
    if cch_data < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    write_utf16_str(lc_data, cch_data as usize, val);
    needed
}

unsafe extern "win64" fn enum_system_locales_ex(
    callback: Option<unsafe extern "win64" fn(*const u16, u32, isize) -> i32>,
    _flags: u32,
    lparam: isize,
    _reserved: *mut c_void,
) -> i32 {
    if let Some(cb) = callback {
        let en_us: [u16; 6] = [
            b'e' as u16,
            b'n' as u16,
            b'-' as u16,
            b'U' as u16,
            b'S' as u16,
            0,
        ];
        let _ = unsafe { cb(en_us.as_ptr(), 1, lparam) };
    }
    1
}

unsafe extern "win64" fn get_date_format_ex(
    _locale_name: *const u16,
    _flags: u32,
    date: *const SystemTime,
    _format: *const u16,
    date_str: *mut u16,
    cch_date: i32,
    _calendar: *const u16,
) -> i32 {
    let mut st = SystemTime::default();
    if date.is_null() {
        unsafe { get_local_time(&mut st) };
    } else {
        st = unsafe { *date };
    }
    let formatted = format!("{:02}/{:02}/{:04}", st.month, st.day, st.year);
    let needed = formatted.len() as i32 + 1;
    if date_str.is_null() || cch_date == 0 {
        return needed;
    }
    if cch_date < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    write_utf16_str(date_str, cch_date as usize, &formatted);
    needed
}

unsafe extern "win64" fn get_time_format_ex(
    _locale_name: *const u16,
    _flags: u32,
    time: *const SystemTime,
    _format: *const u16,
    time_str: *mut u16,
    cch_time: i32,
) -> i32 {
    let mut st = SystemTime::default();
    if time.is_null() {
        unsafe { get_local_time(&mut st) };
    } else {
        st = unsafe { *time };
    }
    let formatted = format!("{:02}:{:02}:{:02}", st.hour, st.minute, st.second);
    let needed = formatted.len() as i32 + 1;
    if time_str.is_null() || cch_time == 0 {
        return needed;
    }
    if cch_time < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    write_utf16_str(time_str, cch_time as usize, &formatted);
    needed
}

unsafe extern "win64" fn format_message_a(
    flags: u32,
    _source: *const c_void,
    message_id: u32,
    _language_id: u32,
    buffer: *mut u8,
    size: u32,
    _arguments: *mut c_void,
) -> u32 {
    if buffer.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let msg = format!("Win32 error {message_id}");
    let bytes = msg.as_bytes();
    if (flags & FORMAT_MESSAGE_ALLOCATE_BUFFER) != 0 {
        let alloc = unsafe { libc::malloc(bytes.len() + 1) as *mut u8 };
        if alloc.is_null() {
            return 0;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), alloc, bytes.len());
            *alloc.add(bytes.len()) = 0;
            *(buffer as *mut *mut u8) = alloc;
        }
        return bytes.len() as u32;
    }
    if size == 0 {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let n = bytes.len().min(size as usize - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, n);
        *buffer.add(n) = 0;
    }
    n as u32
}

unsafe extern "win64" fn format_message_w(
    flags: u32,
    _source: *const c_void,
    message_id: u32,
    _language_id: u32,
    buffer: *mut u16,
    size: u32,
    _arguments: *mut c_void,
) -> u32 {
    if buffer.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let msg = format!("Win32 error {message_id}");
    let units: Vec<u16> = msg.encode_utf16().collect();
    if (flags & FORMAT_MESSAGE_ALLOCATE_BUFFER) != 0 {
        let alloc =
            unsafe { libc::malloc((units.len() + 1) * std::mem::size_of::<u16>()) as *mut u16 };
        if alloc.is_null() {
            return 0;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(units.as_ptr(), alloc, units.len());
            *alloc.add(units.len()) = 0;
            *(buffer as *mut *mut u16) = alloc;
        }
        return units.len() as u32;
    }
    if size == 0 {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let n = units.len().min(size as usize - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buffer, n);
        *buffer.add(n) = 0;
    }
    n as u32
}

unsafe extern "win64" fn encode_pointer(ptr: *mut c_void) -> *mut c_void {
    ((ptr as usize) ^ pointer_cookie()) as *mut c_void
}

unsafe extern "win64" fn decode_pointer(ptr: *mut c_void) -> *mut c_void {
    ((ptr as usize) ^ pointer_cookie()) as *mut c_void
}

unsafe extern "win64" fn wer_register_file(
    _file: *const u16,
    _reg_file_type: u32,
    _flags: u32,
) -> i32 {
    0
}

unsafe extern "win64" fn wer_unregister_file(_file: *const u16) -> i32 {
    0
}

unsafe extern "win64" fn wer_register_memory_block(_address: *const c_void, _size: u32) -> i32 {
    0
}

unsafe extern "win64" fn wer_unregister_memory_block(_address: *const c_void) -> i32 {
    0
}

unsafe extern "win64" fn register_app_state_change_notification(
    _routine: *const c_void,
    _context: *mut c_void,
    registration: *mut *mut c_void,
) -> u32 {
    if !registration.is_null() {
        let id = APP_NOTIFY_SEQ.fetch_add(1, Ordering::Relaxed);
        unsafe { *registration = id as *mut c_void };
    }
    ERROR_SUCCESS
}

unsafe extern "win64" fn unregister_app_state_change_notification(_registration: *mut c_void) {}

unsafe extern "win64" fn register_app_constrained_change_notification(
    _routine: *const c_void,
    _context: *mut c_void,
    registration: *mut *mut c_void,
) -> u32 {
    if !registration.is_null() {
        let id = APP_NOTIFY_SEQ.fetch_add(1, Ordering::Relaxed);
        unsafe { *registration = id as *mut c_void };
    }
    ERROR_SUCCESS
}

unsafe extern "win64" fn unregister_app_constrained_change_notification(
    _registration: *mut c_void,
) {
}

unsafe extern "win64" fn app_policy_get_process_termination_method(
    _token: *mut c_void,
    policy: *mut u32,
) -> i32 {
    if !policy.is_null() {
        unsafe { *policy = 0 };
    }
    0
}

unsafe extern "win64" fn app_policy_get_thread_initialization_type(
    _token: *mut c_void,
    policy: *mut u32,
) -> i32 {
    if !policy.is_null() {
        unsafe { *policy = 0 };
    }
    0
}

unsafe extern "win64" fn app_policy_get_show_developer_diagnostic(
    _token: *mut c_void,
    policy: *mut u32,
) -> i32 {
    if !policy.is_null() {
        unsafe { *policy = 0 };
    }
    0
}

unsafe extern "win64" fn app_policy_get_windowing_model(
    _token: *mut c_void,
    policy: *mut u32,
) -> i32 {
    if !policy.is_null() {
        unsafe { *policy = 1 };
    }
    0
}

unsafe extern "win64" fn get_system_directory_w(buffer: *mut u16, size: u32) -> u32 {
    let s = "/usr/lib";
    if buffer.is_null() || (size as usize) <= s.len() {
        return (s.len() + 1) as u32;
    }
    write_utf16_str(buffer, size as usize, s) as u32
}

unsafe extern "win64" fn get_system_directory_a(buffer: *mut u8, size: u32) -> u32 {
    let s = b"/usr/lib";
    if buffer.is_null() || (size as usize) <= s.len() {
        return (s.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), buffer, s.len());
        *buffer.add(s.len()) = 0;
    }
    s.len() as u32
}

unsafe extern "win64" fn get_version_ex_w(info: *mut OsVersionInfoW) -> i32 {
    if info.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe {
        (*info).major_version = 10;
        (*info).minor_version = 0;
        (*info).build_number = 22621;
        (*info).platform_id = 2;
        (*info).csd_version[0] = 0;
    }
    1
}

unsafe extern "win64" fn get_version_ex_a(info: *mut OsVersionInfoA) -> i32 {
    if info.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe {
        (*info).major_version = 10;
        (*info).minor_version = 0;
        (*info).build_number = 22621;
        (*info).platform_id = 2;
        (*info).csd_version[0] = 0;
    }
    1
}

pub fn resolve(name: &str) -> Option<usize> {
    let addr: usize = match name {
        "AddVectoredExceptionHandler" => win_add_vectored_exception_handler as *const () as usize,
        "AppPolicyGetProcessTerminationMethod" => {
            app_policy_get_process_termination_method as *const () as usize
        }
        "AppPolicyGetShowDeveloperDiagnostic" => {
            app_policy_get_show_developer_diagnostic as *const () as usize
        }
        "AppPolicyGetThreadInitializationType" => {
            app_policy_get_thread_initialization_type as *const () as usize
        }
        "AppPolicyGetWindowingModel" => app_policy_get_windowing_model as *const () as usize,
        "CompareStringEx" => compare_string_ex as *const () as usize,
        "DebugBreak" => debug_break as *const () as usize,
        "DecodePointer" => decode_pointer as *const () as usize,
        "DisableThreadLibraryCalls" => disable_thread_library_calls as *const () as usize,
        "EncodePointer" => encode_pointer as *const () as usize,
        "EnumSystemLocalesEx" => enum_system_locales_ex as *const () as usize,
        "FileTimeToSystemTime" => file_time_to_system_time as *const () as usize,
        "FlsAlloc" => win_fls_alloc as *const () as usize,
        "FlsFree" => win_fls_free as *const () as usize,
        "FlsGetValue" => win_fls_get_value as *const () as usize,
        "FlsSetValue" => win_fls_set_value as *const () as usize,
        "FormatMessageA" => format_message_a as *const () as usize,
        "FormatMessageW" => format_message_w as *const () as usize,
        "FreeLibrary" => free_library as *const () as usize,
        "GetDateFormatEx" => get_date_format_ex as *const () as usize,
        "GetDynamicTimeZoneInformation" => {
            get_dynamic_time_zone_information as *const () as usize
        }
        "GetLastError" => win_get_last_error as *const () as usize,
        "GetLocalTime" => get_local_time as *const () as usize,
        "GetLocaleInfoEx" => get_locale_info_ex as *const () as usize,
        "GetLogicalProcessorInformation" => get_logical_processor_information as *const () as usize,
        "GetLogicalProcessorInformationEx" => {
            get_logical_processor_information_ex as *const () as usize
        }
        "GetModuleFileNameA" => get_module_file_name_a as *const () as usize,
        "GetModuleFileNameW" => get_module_file_name_w as *const () as usize,
        "GetModuleHandleA" => get_module_handle_a as *const () as usize,
        "GetModuleHandleExA" => get_module_handle_ex_a as *const () as usize,
        "GetModuleHandleExW" => get_module_handle_ex_w as *const () as usize,
        "GetModuleHandleW" => get_module_handle_w as *const () as usize,
        "GetNativeSystemInfo" => get_system_info as *const () as usize,
        "GetProcAddress" => get_proc_address as *const () as usize,
        "GetSystemDirectoryA" => get_system_directory_a as *const () as usize,
        "GetSystemDirectoryW" => get_system_directory_w as *const () as usize,
        "GetSystemInfo" => get_system_info as *const () as usize,
        "GetSystemTime" => get_system_time as *const () as usize,
        "GetSystemTimeAsFileTime" => get_system_time_as_file_time as *const () as usize,
        "GetSystemTimePreciseAsFileTime" => get_system_time_as_file_time as *const () as usize,
        "GetTickCount" => get_tick_count as *const () as usize,
        "GetTickCount64" => get_tick_count64 as *const () as usize,
        "GetTimeFormatEx" => get_time_format_ex as *const () as usize,
        "GetTimeZoneInformation" => get_time_zone_information as *const () as usize,
        "GetTimeZoneInformationForYear" => {
            get_time_zone_information_for_year as *const () as usize
        }
        "GetUserDefaultGeoName" => get_user_default_geo_name as *const () as usize,
        "GetUserDefaultLocaleName" => get_user_default_locale_name as *const () as usize,
        "GetVersionExA" => get_version_ex_a as *const () as usize,
        "GetVersionExW" => get_version_ex_w as *const () as usize,
        "GlobalMemoryStatusEx" => global_memory_status_ex as *const () as usize,
        "IsDebuggerPresent" => is_debugger_present as *const () as usize,
        "IsProcessorFeaturePresent" => is_processor_feature_present as *const () as usize,
        "IsValidLocaleName" => is_valid_locale_name as *const () as usize,
        "LCMapStringEx" => lc_map_string_ex as *const () as usize,
        "LoadLibraryA" => load_library_a as *const () as usize,
        "LoadLibraryExA" => load_library_ex_a as *const () as usize,
        "LoadLibraryExW" => load_library_ex_w as *const () as usize,
        "LoadLibraryW" => load_library_w as *const () as usize,
        "LocaleNameToLCID" => locale_name_to_lcid as *const () as usize,
        "OutputDebugStringA" => output_debug_string_a as *const () as usize,
        "OutputDebugStringW" => output_debug_string_w as *const () as usize,
        "QueryPerformanceCounter" => query_performance_counter as *const () as usize,
        "QueryPerformanceFrequency" => query_performance_frequency as *const () as usize,
        "RaiseException" => raise_exception as *const () as usize,
        "RaiseFailFastException" => raise_fail_fast_exception as *const () as usize,
        "RegisterAppConstrainedChangeNotification" => {
            register_app_constrained_change_notification as *const () as usize
        }
        "RegisterAppStateChangeNotification" => {
            register_app_state_change_notification as *const () as usize
        }
        "RemoveVectoredExceptionHandler" => {
            win_remove_vectored_exception_handler as *const () as usize
        }
        "RtlAddFunctionTable" => win_rtl_add_function_table as *const () as usize,
        "RtlCaptureContext" => win_rtl_capture_context as *const () as usize,
        "RtlCaptureStackBackTrace" => win_rtl_capture_stack_back_trace as *const () as usize,
        "RtlDeleteFunctionTable" => win_rtl_delete_function_table as *const () as usize,
        "RtlLookupFunctionEntry" => win_rtl_lookup_function_entry as *const () as usize,
        "RtlPcToFileHeader" => win_rtl_pc_to_file_header as *const () as usize,
        "RtlRaiseException" => win_rtl_raise_exception as *const () as usize,
        "RtlRestoreContext" => win_rtl_restore_context as *const () as usize,
        "RtlUnwindEx" => win_rtl_unwind_ex as *const () as usize,
        "RtlVirtualUnwind" => win_rtl_virtual_unwind as *const () as usize,
        "SetLastError" => win_set_last_error as *const () as usize,
        "SetUnhandledExceptionFilter" => win_set_unhandled_exception_filter as *const () as usize,
        "SystemTimeToFileTime" => system_time_to_file_time as *const () as usize,
        "UnhandledExceptionFilter" => unhandled_exception_filter as *const () as usize,
        "UnregisterAppConstrainedChangeNotification" => {
            unregister_app_constrained_change_notification as *const () as usize
        }
        "UnregisterAppStateChangeNotification" => {
            unregister_app_state_change_notification as *const () as usize
        }
        "WerRegisterFile" => wer_register_file as *const () as usize,
        "WerRegisterMemoryBlock" => wer_register_memory_block as *const () as usize,
        "WerUnregisterFile" => wer_unregister_file as *const () as usize,
        "WerUnregisterMemoryBlock" => wer_unregister_memory_block as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

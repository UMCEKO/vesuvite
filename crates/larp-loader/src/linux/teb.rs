use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::cell::Cell;
use std::ffi::c_void;
use std::mem::offset_of;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, OnceLock, RwLock};

use larp_pe::ImageInfo;

pub const MAX_STATIC_TLS_MODULES: usize = 64;
pub const TLS_MINIMUM_AVAILABLE: usize = 64;
pub const TLS_EXPANSION_SLOTS: usize = 1024;
pub const ARCH_SET_GS: libc::c_int = 0x1001;

const TLS_TOTAL_SLOTS: usize = TLS_MINIMUM_AVAILABLE + TLS_EXPANSION_SLOTS;
const TLS_BITMAP_WORDS: usize = TLS_TOTAL_SLOTS / 64;
const FLS_MAX_SLOTS: usize = 256;
const FLS_BITMAP_WORDS: usize = FLS_MAX_SLOTS / 64;
const SIGALTSTACK_SIZE: usize = 64 * 1024;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;

type FlsCallback = unsafe extern "win64" fn(*mut c_void);

#[repr(C, align(16))]
pub struct Peb {
    pub inherited_address_space: u8,
    pub read_image_file_exec_options: u8,
    pub being_debugged: u8,
    pub bit_field: u8,
    pub _pad0: u32,
    pub mutant: usize,
    pub image_base_address: usize,
    pub ldr: *mut c_void,
    pub process_parameters: *mut c_void,
    pub sub_system_data: *mut c_void,
    pub process_heap: *mut c_void,
    pub _pad1: [u8; 0x80],
    pub number_of_processors: u32,
    pub _pad2: [u8; 0x5C],
    pub os_major_version: u32,
    pub os_minor_version: u32,
    pub os_build_number: u16,
    pub os_csd_version: u16,
    pub os_platform_id: u32,
}

#[repr(C, align(16))]
pub struct Teb {
    pub exception_list: usize,
    pub stack_base: usize,
    pub stack_limit: usize,
    pub sub_system_tib: usize,
    pub fiber_data: usize,
    pub arbitrary_user_pointer: usize,
    pub self_ptr: *mut Teb,
    pub environment_pointer: usize,
    pub unique_process: usize,
    pub unique_thread: usize,
    pub active_rpc_handle: usize,
    pub thread_local_storage_pointer: *mut *mut u8,
    pub peb: *mut Peb,
    pub last_error_value: u32,
    pub count_of_owned_critical_sections: u32,
    pub _pad_to_tls: [u8; 0x1480 - 0x70],
    pub tls_slots: [*mut c_void; TLS_MINIMUM_AVAILABLE],
    pub _pad_to_expansion: [u8; 0x1780 - (0x1480 + 64 * 8)],
    pub tls_expansion_slots: *mut [*mut c_void; TLS_EXPANSION_SLOTS],
    pub _pad_to_fls: [u8; 0x17C8 - 0x1788],
    pub fls_data: *mut c_void,
    pub _pad_end: [u8; 0x1830 - 0x17D0],
}

const _: () = {
    assert!(offset_of!(Teb, exception_list) == 0x00);
    assert!(offset_of!(Teb, stack_base) == 0x08);
    assert!(offset_of!(Teb, stack_limit) == 0x10);
    assert!(offset_of!(Teb, self_ptr) == 0x30);
    assert!(offset_of!(Teb, unique_process) == 0x40);
    assert!(offset_of!(Teb, unique_thread) == 0x48);
    assert!(offset_of!(Teb, thread_local_storage_pointer) == 0x58);
    assert!(offset_of!(Teb, peb) == 0x60);
    assert!(offset_of!(Teb, last_error_value) == 0x68);
    assert!(offset_of!(Teb, tls_slots) == 0x1480);
    assert!(offset_of!(Teb, tls_expansion_slots) == 0x1780);
    assert!(offset_of!(Teb, fls_data) == 0x17C8);
    assert!(offset_of!(Peb, being_debugged) == 0x02);
    assert!(offset_of!(Peb, image_base_address) == 0x10);
    assert!(offset_of!(Peb, process_heap) == 0x30);
    assert!(offset_of!(Peb, number_of_processors) == 0xB8);
    assert!(offset_of!(Peb, os_major_version) == 0x118);
    assert!(offset_of!(Peb, os_minor_version) == 0x11C);
    assert!(offset_of!(Peb, os_build_number) == 0x120);
};

struct StaticTlsTemplate {
    image_base: usize,
    index: usize,
    raw_data: Vec<u8>,
    alloc_layout: Layout,
    retired: bool,
}

impl StaticTlsTemplate {
    fn layout(&self) -> Layout {
        self.alloc_layout
    }
}

struct LiveTeb {
    teb: usize,
    altstack: usize,
}

static PEB_ADDR: LazyLock<usize> = LazyLock::new(|| {
    let layout = Layout::new::<Peb>();
    let ptr = unsafe { alloc_zeroed(layout) } as *mut Peb;
    assert!(!ptr.is_null(), "failed to allocate PEB");
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(8);
    unsafe {
        (*ptr).number_of_processors = cpus;
        (*ptr).os_major_version = 10;
        (*ptr).os_minor_version = 0;
        (*ptr).os_build_number = 22621;
        (*ptr).os_platform_id = 2;
    }
    ptr as usize
});

static STATIC_TLS_TEMPLATES: LazyLock<RwLock<Vec<StaticTlsTemplate>>> =
    LazyLock::new(|| RwLock::new(Vec::new()));
static LIVE_TEBS: LazyLock<RwLock<Vec<LiveTeb>>> = LazyLock::new(|| RwLock::new(Vec::new()));
static NEXT_DLL_TLS_INDEX: AtomicU32 = AtomicU32::new(1);
static TITLE_TLS_INDEX: AtomicU32 = AtomicU32::new(u32::MAX);
static TEB_PTHREAD_KEY: OnceLock<libc::pthread_key_t> = OnceLock::new();
static DETACH_HOOK: AtomicUsize = AtomicUsize::new(0);

static TLS_BITMAP: [AtomicU64; TLS_BITMAP_WORDS] = [const { AtomicU64::new(0) }; TLS_BITMAP_WORDS];
static FLS_BITMAP: [AtomicU64; FLS_BITMAP_WORDS] = [const { AtomicU64::new(0) }; FLS_BITMAP_WORDS];
static FLS_CALLBACKS: LazyLock<RwLock<[Option<FlsCallback>; FLS_MAX_SLOTS]>> =
    LazyLock::new(|| RwLock::new([None; FLS_MAX_SLOTS]));

thread_local! {
    static CURRENT_TEB: Cell<*mut Teb> = const { Cell::new(null_mut()) };
}

pub fn register_static_tls(base: usize, info: &ImageInfo) {
    let Some(tls) = &info.tls else { return };
    let dir = (base + tls.directory_rva as usize) as *const u8;
    let raw_start = unsafe { dir.cast::<u64>().read_unaligned() } as usize;
    let raw_end = unsafe { dir.add(8).cast::<u64>().read_unaligned() } as usize;
    let address_of_index = unsafe { dir.add(16).cast::<u64>().read_unaligned() } as usize;
    let size_of_zero_fill = unsafe { dir.add(32).cast::<u32>().read_unaligned() } as usize;
    let characteristics = unsafe { dir.add(36).cast::<u32>().read_unaligned() };

    let enc = (characteristics >> 20) & 0xF;
    let align = if enc == 0 { 16 } else { 1usize << (enc - 1) };

    let index = if !info.is_dll() {
        TITLE_TLS_INDEX.store(0, Ordering::Release);
        0
    } else {
        NEXT_DLL_TLS_INDEX.fetch_add(1, Ordering::Relaxed) as usize
    };
    if index >= MAX_STATIC_TLS_MODULES {
        tracing::error!(index, "static TLS module limit exceeded");
        return;
    }

    if address_of_index != 0 {
        unsafe {
            (address_of_index as *mut u32).write_unaligned(index as u32);
        }
    }

    let raw_len = raw_end.saturating_sub(raw_start);
    let raw_data = if raw_len > 0 && raw_start != 0 {
        unsafe { std::slice::from_raw_parts(raw_start as *const u8, raw_len).to_vec() }
    } else {
        Vec::new()
    };
    let alloc_layout = Layout::from_size_align(
        (raw_data.len() + size_of_zero_fill).max(16),
        align.max(16).next_power_of_two(),
    )
    .expect("valid static TLS layout");
    let template = StaticTlsTemplate {
        image_base: base,
        index,
        raw_data,
        alloc_layout,
        retired: false,
    };

    let mut templates = STATIC_TLS_TEMPLATES
        .write()
        .unwrap_or_else(|e| e.into_inner());
    let tmpl_idx = templates.len();
    templates.push(template);

    let live = LIVE_TEBS.read().unwrap_or_else(|e| e.into_inner());
    for entry in live.iter() {
        let teb = entry.teb as *mut Teb;
        let block = alloc_static_tls_block(&templates[tmpl_idx]);
        unsafe {
            let slot = (*teb).thread_local_storage_pointer.add(index);
            slot.write_volatile(block);
        }
    }
}

pub fn unregister_static_tls(base: usize) {
    let mut templates = STATIC_TLS_TEMPLATES
        .write()
        .unwrap_or_else(|e| e.into_inner());
    for tmpl in templates.iter_mut() {
        if tmpl.image_base == base {
            tmpl.retired = true;
            tmpl.raw_data.clear();
        }
    }
}

pub fn title_tls_index() -> Option<u32> {
    let idx = TITLE_TLS_INDEX.load(Ordering::Acquire);
    (idx != u32::MAX).then_some(idx)
}

pub fn set_peb_image_base(base: usize) {
    let peb = peb_ptr();
    unsafe {
        (*peb).image_base_address = base;
    }
}

pub fn peb_ptr() -> *mut Peb {
    *PEB_ADDR as *mut Peb
}

pub fn init_thread_teb() -> *mut Teb {
    if let Some(existing) = current_teb() {
        return existing;
    }

    let teb = unsafe { alloc_zeroed(Layout::new::<Teb>()) } as *mut Teb;
    assert!(!teb.is_null(), "failed to allocate TEB");

    let tls_array =
        unsafe { alloc_zeroed(Layout::new::<[*mut u8; MAX_STATIC_TLS_MODULES]>()) } as *mut *mut u8;
    assert!(!tls_array.is_null(), "failed to allocate static TLS array");

    let (stack_limit, stack_base) = query_current_stack_bounds();
    let altstack = install_thread_sigaltstack();

    unsafe {
        (*teb).stack_base = stack_base;
        (*teb).stack_limit = stack_limit;
        (*teb).self_ptr = teb;
        (*teb).unique_process = libc::getpid() as usize;
        (*teb).unique_thread = libc::syscall(libc::SYS_gettid) as usize;
        (*teb).thread_local_storage_pointer = tls_array;
        (*teb).peb = peb_ptr();
    }

    {
        let templates = STATIC_TLS_TEMPLATES
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let mut live = LIVE_TEBS.write().unwrap_or_else(|e| e.into_inner());
        for tmpl in templates.iter() {
            if tmpl.retired {
                continue;
            }
            let block = alloc_static_tls_block(tmpl);
            unsafe {
                tls_array.add(tmpl.index).write(block);
            }
        }
        live.push(LiveTeb {
            teb: teb as usize,
            altstack,
        });
    }

    let rc = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, teb as usize) };
    assert!(
        rc == 0,
        "arch_prctl(ARCH_SET_GS) failed: {}",
        std::io::Error::last_os_error()
    );

    CURRENT_TEB.with(|cell| cell.set(teb));
    let key = teb_pthread_key();
    unsafe {
        libc::pthread_setspecific(key, teb.cast());
    }
    teb
}

pub fn ensure_current_thread_teb() -> *mut Teb {
    CURRENT_TEB.with(|cell| {
        let ptr = cell.get();
        if !ptr.is_null() {
            ptr
        } else {
            init_thread_teb()
        }
    })
}

pub fn current_teb() -> Option<*mut Teb> {
    CURRENT_TEB
        .try_with(|cell| {
            let ptr = cell.get();
            (!ptr.is_null()).then_some(ptr)
        })
        .ok()
        .flatten()
}

pub fn get_last_error() -> u32 {
    let teb = ensure_current_thread_teb();
    unsafe { (*teb).last_error_value }
}

pub fn set_last_error(err: u32) {
    let teb = ensure_current_thread_teb();
    unsafe {
        (*teb).last_error_value = err;
    }
}

pub fn tls_alloc() -> u32 {
    if let Some(idx) = bitmap_alloc(&TLS_BITMAP) {
        let _ = tls_set_value(idx, null_mut());
        idx
    } else {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        u32::MAX
    }
}

pub fn tls_free(idx: u32) -> bool {
    let i = idx as usize;
    if i >= TLS_TOTAL_SLOTS || !bitmap_is_set(&TLS_BITMAP, i) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return false;
    }
    {
        let live = LIVE_TEBS.read().unwrap_or_else(|e| e.into_inner());
        for entry in live.iter() {
            let teb = entry.teb as *mut Teb;
            unsafe {
                if i < TLS_MINIMUM_AVAILABLE {
                    (*teb).tls_slots[i] = null_mut();
                } else {
                    let exp = (*teb).tls_expansion_slots;
                    if !exp.is_null() {
                        (*exp)[i - TLS_MINIMUM_AVAILABLE] = null_mut();
                    }
                }
            }
        }
    }
    if !bitmap_free(&TLS_BITMAP, i) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return false;
    }
    true
}

pub fn tls_get_value(idx: u32) -> *mut c_void {
    let teb = ensure_current_thread_teb();
    let i = idx as usize;
    if i < TLS_MINIMUM_AVAILABLE {
        unsafe {
            (*teb).last_error_value = 0;
            (*teb).tls_slots[i]
        }
    } else if i < TLS_TOTAL_SLOTS {
        unsafe {
            (*teb).last_error_value = 0;
            let exp = (*teb).tls_expansion_slots;
            if exp.is_null() {
                null_mut()
            } else {
                (*exp)[i - TLS_MINIMUM_AVAILABLE]
            }
        }
    } else {
        unsafe {
            (*teb).last_error_value = ERROR_INVALID_PARAMETER;
        }
        null_mut()
    }
}

pub fn tls_set_value(idx: u32, val: *mut c_void) -> bool {
    let teb = ensure_current_thread_teb();
    let i = idx as usize;
    if i < TLS_MINIMUM_AVAILABLE {
        unsafe {
            (*teb).tls_slots[i] = val;
        }
        true
    } else if i < TLS_TOTAL_SLOTS {
        unsafe {
            let mut exp = (*teb).tls_expansion_slots;
            if exp.is_null() {
                exp = alloc_zeroed(Layout::new::<[*mut c_void; TLS_EXPANSION_SLOTS]>()).cast();
                if exp.is_null() {
                    (*teb).last_error_value = ERROR_NOT_ENOUGH_MEMORY;
                    return false;
                }
                (*teb).tls_expansion_slots = exp;
            }
            (*exp)[i - TLS_MINIMUM_AVAILABLE] = val;
        }
        true
    } else {
        unsafe {
            (*teb).last_error_value = ERROR_INVALID_PARAMETER;
        }
        false
    }
}

pub fn fls_alloc(cb: Option<FlsCallback>) -> u32 {
    if let Some(idx) = bitmap_alloc(&FLS_BITMAP) {
        {
            let mut cbs = FLS_CALLBACKS.write().unwrap_or_else(|e| e.into_inner());
            cbs[idx as usize] = cb;
        }
        let _ = fls_set_value(idx, null_mut());
        idx
    } else {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        u32::MAX
    }
}

pub fn fls_free(idx: u32) -> bool {
    let i = idx as usize;
    if i >= FLS_MAX_SLOTS {
        set_last_error(ERROR_INVALID_PARAMETER);
        return false;
    }
    let mut pending = Vec::new();
    {
        let mut cbs = FLS_CALLBACKS.write().unwrap_or_else(|e| e.into_inner());
        if !bitmap_is_set(&FLS_BITMAP, i) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return false;
        }
        let cb = cbs[i].take();
        {
            let live = LIVE_TEBS.read().unwrap_or_else(|e| e.into_inner());
            for entry in live.iter() {
                let teb = entry.teb as *mut Teb;
                let data = unsafe { (*teb).fls_data };
                if data.is_null() {
                    continue;
                }
                let slots = data as *const [std::sync::atomic::AtomicPtr<c_void>; FLS_MAX_SLOTS];
                let old = unsafe { (*slots)[i].swap(null_mut(), Ordering::AcqRel) };
                if !old.is_null()
                    && let Some(f) = cb
                {
                    pending.push((f, old));
                }
            }
        }
        if !bitmap_free(&FLS_BITMAP, i) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return false;
        }
    }
    for (f, val) in pending {
        unsafe {
            f(val);
        }
    }
    true
}

pub fn fls_get_value(idx: u32) -> *mut c_void {
    let teb = ensure_current_thread_teb();
    let i = idx as usize;
    if i >= FLS_MAX_SLOTS {
        unsafe {
            (*teb).last_error_value = ERROR_INVALID_PARAMETER;
        }
        return null_mut();
    }
    unsafe {
        (*teb).last_error_value = 0;
        let data = (*teb).fls_data;
        if data.is_null() {
            null_mut()
        } else {
            let slots = data as *const [std::sync::atomic::AtomicPtr<c_void>; FLS_MAX_SLOTS];
            (*slots)[i].load(Ordering::Acquire)
        }
    }
}

pub fn fls_set_value(idx: u32, val: *mut c_void) -> bool {
    let teb = ensure_current_thread_teb();
    let i = idx as usize;
    if i >= FLS_MAX_SLOTS {
        unsafe {
            (*teb).last_error_value = ERROR_INVALID_PARAMETER;
        }
        return false;
    }
    unsafe {
        let mut data = (*teb).fls_data;
        if data.is_null() {
            data = alloc_zeroed(Layout::new::<[*mut c_void; FLS_MAX_SLOTS]>()).cast();
            if data.is_null() {
                (*teb).last_error_value = ERROR_NOT_ENOUGH_MEMORY;
                return false;
            }
            (*teb).fls_data = data;
        }
        let slots = data as *const [std::sync::atomic::AtomicPtr<c_void>; FLS_MAX_SLOTS];
        (*slots)[i].store(val, Ordering::Release);
    }
    true
}

pub fn set_thread_detach_hook(f: fn()) {
    DETACH_HOOK.store(f as usize, Ordering::Release);
}

fn alloc_static_tls_block(template: &StaticTlsTemplate) -> *mut u8 {
    let layout = template.layout();
    let ptr = unsafe { alloc_zeroed(layout) };
    assert!(!ptr.is_null(), "failed to allocate static TLS block");
    if !template.raw_data.is_empty() {
        unsafe {
            std::ptr::copy_nonoverlapping(template.raw_data.as_ptr(), ptr, template.raw_data.len());
        }
    }
    ptr
}

fn query_current_stack_bounds() -> (usize, usize) {
    let mut attr: libc::pthread_attr_t = unsafe { std::mem::zeroed() };
    let mut addr: *mut c_void = null_mut();
    let mut size: libc::size_t = 0;
    let ok = unsafe {
        if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) == 0 {
            let rc = libc::pthread_attr_getstack(&attr, &mut addr, &mut size);
            libc::pthread_attr_destroy(&mut attr);
            rc == 0
        } else {
            false
        }
    };
    if ok && !addr.is_null() && size > 0 {
        let limit = addr as usize;
        (limit, limit.wrapping_add(size))
    } else {
        let sp = (&attr as *const _ as usize) & !0xFFF;
        (sp.saturating_sub(1 << 20), sp.saturating_add(0x1000))
    }
}

fn install_thread_sigaltstack() -> usize {
    let mut old: libc::stack_t = unsafe { std::mem::zeroed() };
    if unsafe { libc::sigaltstack(std::ptr::null(), &mut old) } == 0
        && old.ss_flags & libc::SS_DISABLE == 0
        && old.ss_size >= SIGALTSTACK_SIZE
    {
        return 0;
    }
    let buf = unsafe {
        libc::mmap(
            null_mut(),
            SIGALTSTACK_SIZE,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if buf == libc::MAP_FAILED {
        return 0;
    }
    let ss = libc::stack_t {
        ss_sp: buf,
        ss_flags: 0,
        ss_size: SIGALTSTACK_SIZE,
    };
    if unsafe { libc::sigaltstack(&ss, null_mut()) } != 0 {
        unsafe {
            libc::munmap(buf, SIGALTSTACK_SIZE);
        }
        return 0;
    }
    buf as usize
}

fn teb_pthread_key() -> libc::pthread_key_t {
    *TEB_PTHREAD_KEY.get_or_init(|| {
        let mut key: libc::pthread_key_t = 0;
        let rc = unsafe { libc::pthread_key_create(&mut key, Some(teb_thread_destructor)) };
        assert!(rc == 0, "pthread_key_create failed: {rc}");
        key
    })
}

pub fn teardown_current_thread_teb() {
    let teb = CURRENT_TEB
        .try_with(|cell| cell.replace(null_mut()))
        .ok()
        .unwrap_or(null_mut());
    if teb.is_null() {
        return;
    }
    if let Some(&key) = TEB_PTHREAD_KEY.get() {
        unsafe {
            libc::pthread_setspecific(key, null_mut());
        }
    }
    unsafe { teb_thread_destructor(teb.cast()) };
}

unsafe extern "C" fn teb_thread_destructor(raw: *mut c_void) {
    if raw.is_null() {
        return;
    }
    let teb = raw as *mut Teb;

    let hook = DETACH_HOOK.load(Ordering::Acquire);
    if hook != 0 {
        let f: fn() = unsafe { std::mem::transmute(hook) };
        f();
    }

    let altstack = {
        let mut live = LIVE_TEBS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = live.iter().position(|e| e.teb == teb as usize) {
            live.swap_remove(pos).altstack
        } else {
            0
        }
    };

    let fls_data = unsafe { (*teb).fls_data };
    if !fls_data.is_null() {
        let callbacks = *FLS_CALLBACKS.read().unwrap_or_else(|e| e.into_inner());
        let slots = fls_data as *const [std::sync::atomic::AtomicPtr<c_void>; FLS_MAX_SLOTS];
        for i in 0..FLS_MAX_SLOTS {
            let val = unsafe { (*slots)[i].swap(null_mut(), Ordering::AcqRel) };
            if !val.is_null()
                && let Some(cb) = callbacks[i]
            {
                unsafe {
                    cb(val);
                }
            }
        }
    }

    let _ = CURRENT_TEB.try_with(|cell| cell.set(null_mut()));

    unsafe {
        libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, 0usize);
    }

    unsafe {
        let exp = (*teb).tls_expansion_slots;
        if !exp.is_null() {
            dealloc(
                exp.cast(),
                Layout::new::<[*mut c_void; TLS_EXPANSION_SLOTS]>(),
            );
        }
        if !fls_data.is_null() {
            dealloc(
                fls_data.cast(),
                Layout::new::<[*mut c_void; FLS_MAX_SLOTS]>(),
            );
        }
        let tls_array = (*teb).thread_local_storage_pointer;
        if !tls_array.is_null() {
            let templates = STATIC_TLS_TEMPLATES
                .read()
                .unwrap_or_else(|e| e.into_inner());
            for tmpl in templates.iter() {
                let block = tls_array.add(tmpl.index).read();
                if !block.is_null() {
                    dealloc(block, tmpl.layout());
                }
            }
            dealloc(
                tls_array.cast(),
                Layout::new::<[*mut u8; MAX_STATIC_TLS_MODULES]>(),
            );
        }
        dealloc(teb.cast(), Layout::new::<Teb>());
    }

    if altstack != 0 {
        let disable = libc::stack_t {
            ss_sp: null_mut(),
            ss_flags: libc::SS_DISABLE,
            ss_size: 0,
        };
        unsafe {
            libc::sigaltstack(&disable, null_mut());
            libc::munmap(altstack as *mut c_void, SIGALTSTACK_SIZE);
        }
    }
}

fn bitmap_alloc<const N: usize>(bitmap: &[AtomicU64; N]) -> Option<u32> {
    for (word_idx, word) in bitmap.iter().enumerate() {
        let mut cur = word.load(Ordering::Relaxed);
        loop {
            let free = !cur;
            if free == 0 {
                break;
            }
            let bit = free.trailing_zeros();
            let next = cur | (1u64 << bit);
            match word.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return Some((word_idx * 64 + bit as usize) as u32),
                Err(actual) => cur = actual,
            }
        }
    }
    None
}

fn bitmap_is_set<const N: usize>(bitmap: &[AtomicU64; N], idx: usize) -> bool {
    let word = &bitmap[idx / 64];
    let mask = 1u64 << (idx % 64);
    (word.load(Ordering::Acquire) & mask) != 0
}

fn bitmap_free<const N: usize>(bitmap: &[AtomicU64; N], idx: usize) -> bool {
    let word = &bitmap[idx / 64];
    let mask = 1u64 << (idx % 64);
    let prev = word.fetch_and(!mask, Ordering::AcqRel);
    prev & mask != 0
}

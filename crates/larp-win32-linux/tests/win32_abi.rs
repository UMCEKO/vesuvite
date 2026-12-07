#![cfg(target_os = "linux")]

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{null, null_mut};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Duration;

use larp_pe::ImportSymbol;
use larp_win32_linux::handles::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
use larp_win32_linux::kernel_sync::{
    AcquireSRWLockExclusive, AcquireSRWLockShared, ConditionVariable, CreateEventW, CreateMutexW,
    CreateSemaphoreW, ReleaseMutex, ReleaseSRWLockExclusive, ReleaseSRWLockShared,
    ReleaseSemaphore, SetEvent, SleepConditionVariableSRW, SrwLock, TryAcquireSRWLockExclusive,
    WaitForMultipleObjects, WaitForSingleObject, WakeConditionVariable,
};

fn sym_name(name: &str) -> ImportSymbol {
    ImportSymbol::Name {
        hint: 0,
        name: name.to_owned(),
    }
}

fn resolve_required(dll: &str, name: &str) -> usize {
    let addr = larp_win32_linux::resolve(dll, &sym_name(name))
        .unwrap_or_else(|| panic!("missing symbol {dll}!{name}"));
    assert_ne!(addr, 0, "zero address for {dll}!{name}");
    addr
}

#[test]
fn handles_wait_multiple_any_and_all() {
    let ev = unsafe { CreateEventW(null(), 0, 0, null()) };
    let sem = unsafe { CreateSemaphoreW(null(), 0, 2, null()) };
    let mtx = unsafe { CreateMutexW(null(), 1, null()) };
    assert_ne!(ev, 0);
    assert_ne!(sem, 0);
    assert_ne!(mtx, 0);

    let handles = [ev, sem, mtx];
    let waiter_any = std::thread::spawn(move || unsafe {
        WaitForMultipleObjects(handles.len() as u32, handles.as_ptr(), 0, 5_000)
    });

    std::thread::sleep(Duration::from_millis(20));
    let mut prev_count = -1i32;
    assert_eq!(unsafe { ReleaseSemaphore(sem, 1, &mut prev_count) }, 1);
    assert_eq!(prev_count, 0);

    let res_any = waiter_any.join().expect("waiter_any panicked");
    assert_eq!(res_any, WAIT_OBJECT_0 + 1);
    assert_eq!(unsafe { WaitForSingleObject(sem, 0) }, WAIT_TIMEOUT);

    let finished_all = Arc::new(AtomicBool::new(false));
    let finished_all_worker = Arc::clone(&finished_all);
    let waiter_all = std::thread::spawn(move || {
        let rc =
            unsafe { WaitForMultipleObjects(handles.len() as u32, handles.as_ptr(), 1, 5_000) };
        finished_all_worker.store(true, Ordering::Release);
        if rc == WAIT_OBJECT_0 {
            assert_eq!(unsafe { ReleaseMutex(mtx) }, 1);
        }
        rc
    });

    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(unsafe { SetEvent(ev) }, 1);
    std::thread::sleep(Duration::from_millis(15));
    assert!(!finished_all.load(Ordering::Acquire));

    assert_eq!(unsafe { ReleaseSemaphore(sem, 1, null_mut()) }, 1);
    std::thread::sleep(Duration::from_millis(15));
    assert!(!finished_all.load(Ordering::Acquire));

    assert_eq!(unsafe { ReleaseMutex(mtx) }, 1);

    let res_all = waiter_all.join().expect("waiter_all panicked");
    assert_eq!(res_all, WAIT_OBJECT_0);
    assert!(finished_all.load(Ordering::Acquire));

    assert_eq!(unsafe { CloseHandle(ev) }, 1);
    assert_eq!(unsafe { CloseHandle(sem) }, 1);
    assert_eq!(unsafe { CloseHandle(mtx) }, 1);
}

struct SrwCvShared {
    srw: UnsafeCell<SrwLock>,
    cv: UnsafeCell<ConditionVariable>,
    ready: AtomicBool,
    payload: AtomicU32,
}

unsafe impl Sync for SrwCvShared {}

#[test]
fn srwlock_and_condvar_in_place() {
    assert_eq!(size_of::<SrwLock>(), 8);
    assert_eq!(size_of::<ConditionVariable>(), 8);

    let shared = Arc::new(SrwCvShared {
        srw: UnsafeCell::new(unsafe { std::mem::zeroed() }),
        cv: UnsafeCell::new(unsafe { std::mem::zeroed() }),
        ready: AtomicBool::new(false),
        payload: AtomicU32::new(0),
    });

    assert_eq!(unsafe { TryAcquireSRWLockExclusive(shared.srw.get()) }, 1);
    assert_eq!(unsafe { TryAcquireSRWLockExclusive(shared.srw.get()) }, 0);
    unsafe { ReleaseSRWLockExclusive(shared.srw.get()) };

    let producer_state = Arc::clone(&shared);
    let producer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        unsafe { AcquireSRWLockExclusive(producer_state.srw.get()) };
        producer_state.payload.store(0x5EED_1234, Ordering::Relaxed);
        producer_state.ready.store(true, Ordering::Release);
        unsafe { ReleaseSRWLockExclusive(producer_state.srw.get()) };
        unsafe { WakeConditionVariable(producer_state.cv.get()) };
    });

    unsafe { AcquireSRWLockExclusive(shared.srw.get()) };
    while !shared.ready.load(Ordering::Acquire) {
        let ok = unsafe { SleepConditionVariableSRW(shared.cv.get(), shared.srw.get(), 5_000, 0) };
        assert_eq!(ok, 1);
    }
    assert_eq!(shared.payload.load(Ordering::Acquire), 0x5EED_1234);
    unsafe { ReleaseSRWLockExclusive(shared.srw.get()) };

    producer.join().expect("producer panicked");

    unsafe { AcquireSRWLockShared(shared.srw.get()) };
    let timed_out = unsafe { SleepConditionVariableSRW(shared.cv.get(), shared.srw.get(), 10, 1) };
    assert_eq!(timed_out, 0);
    unsafe { ReleaseSRWLockShared(shared.srw.get()) };
}

#[test]
fn win64_crt_utf16_and_va_list_printf() {
    type WcslenFn = unsafe extern "win64" fn(*const u16) -> usize;
    type WcsicmpFn = unsafe extern "win64" fn(*const u16, *const u16) -> i32;
    type MultiByteToWideCharFn =
        unsafe extern "win64" fn(u32, u32, *const u8, i32, *mut u16, i32) -> i32;
    type VsnprintfSFn = unsafe extern "win64" fn(
        u64,
        *mut u8,
        usize,
        usize,
        *const u8,
        *mut c_void,
        *const u64,
    ) -> i32;
    type VsnwprintfSFn = unsafe extern "win64" fn(
        u64,
        *mut u16,
        usize,
        usize,
        *const u16,
        *mut c_void,
        *const u64,
    ) -> i32;

    let wcslen: WcslenFn = unsafe {
        std::mem::transmute(resolve_required(
            "api-ms-win-crt-string-l1-1-0.dll",
            "wcslen",
        ))
    };
    let wcsicmp: WcsicmpFn = unsafe {
        std::mem::transmute(resolve_required(
            "api-ms-win-crt-string-l1-1-0.dll",
            "_wcsicmp",
        ))
    };
    let mb_to_wc: MultiByteToWideCharFn = unsafe {
        std::mem::transmute(resolve_required(
            "api-ms-win-core-string-l1-1-0.dll",
            "MultiByteToWideChar",
        ))
    };
    let vsnprintf_s: VsnprintfSFn = unsafe {
        std::mem::transmute(resolve_required(
            "api-ms-win-crt-stdio-l1-1-0.dll",
            "__stdio_common_vsnprintf_s",
        ))
    };
    let vsnwprintf_s: VsnwprintfSFn = unsafe {
        std::mem::transmute(resolve_required(
            "api-ms-win-crt-stdio-l1-1-0.dll",
            "__stdio_common_vsnwprintf_s",
        ))
    };

    let hello_w: Vec<u16> = "HeLLo\0".encode_utf16().collect();
    let lower_w: Vec<u16> = "hello\0".encode_utf16().collect();
    let other_w: Vec<u16> = "world\0".encode_utf16().collect();
    assert_eq!(unsafe { wcslen(hello_w.as_ptr()) }, 5);
    assert_eq!(unsafe { wcsicmp(hello_w.as_ptr(), lower_w.as_ptr()) }, 0);
    assert!(unsafe { wcsicmp(hello_w.as_ptr(), other_w.as_ptr()) } < 0);

    let utf8_src = "GTA-Larp \u{00E9}\0";
    let needed = unsafe { mb_to_wc(65001, 0, utf8_src.as_ptr(), -1, null_mut(), 0) };
    assert!(needed > 0);
    let mut wide_out = vec![0u16; needed as usize];
    let written = unsafe {
        mb_to_wc(
            65001,
            0,
            utf8_src.as_ptr(),
            -1,
            wide_out.as_mut_ptr(),
            wide_out.len() as i32,
        )
    };
    assert_eq!(written, needed);
    let expected_w: Vec<u16> = utf8_src.encode_utf16().collect();
    assert_eq!(wide_out, expected_w);

    let arg_str = b"larp\0";
    let va_narrow: [u64; 3] = [arg_str.as_ptr() as u64, (-42i32) as i64 as u64, 0x0ABC];
    let mut narrow_buf = [0u8; 64];
    let n = unsafe {
        vsnprintf_s(
            0,
            narrow_buf.as_mut_ptr(),
            narrow_buf.len(),
            usize::MAX,
            b"name=%s val=%d hex=%04x\0".as_ptr(),
            null_mut(),
            va_narrow.as_ptr(),
        )
    };
    let expected_narrow = b"name=larp val=-42 hex=0abc";
    assert_eq!(n, expected_narrow.len() as i32);
    assert_eq!(&narrow_buf[..expected_narrow.len()], expected_narrow);
    assert_eq!(narrow_buf[expected_narrow.len()], 0);

    let fmt_wide: Vec<u16> = "tag=%ls id=%u\0".encode_utf16().collect();
    let tag_wide: Vec<u16> = "Vulkan\0".encode_utf16().collect();
    let va_wide: [u64; 2] = [tag_wide.as_ptr() as u64, 77];
    let mut wide_buf = [0u16; 64];
    let wn = unsafe {
        vsnwprintf_s(
            0,
            wide_buf.as_mut_ptr(),
            wide_buf.len(),
            usize::MAX,
            fmt_wide.as_ptr(),
            null_mut(),
            va_wide.as_ptr(),
        )
    };
    let expected_wide: Vec<u16> = "tag=Vulkan id=77".encode_utf16().collect();
    assert_eq!(wn, expected_wide.len() as i32);
    assert_eq!(&wide_buf[..expected_wide.len()], expected_wide.as_slice());
    assert_eq!(wide_buf[expected_wide.len()], 0);
}

#[repr(C, align(8))]
struct MtxBuf([u8; 80]);

#[repr(C, align(4))]
struct LockitBuf([u8; 4]);

struct SharedMtx {
    buf: UnsafeCell<MtxBuf>,
    counter: AtomicU32,
}

unsafe impl Sync for SharedMtx {}

#[test]
fn msvcp_mtx_and_lockit() {
    type MtxInitInSituFn = unsafe extern "win64" fn(*mut u8, i32);
    type MtxDestroyInSituFn = unsafe extern "win64" fn(*mut u8);
    type MtxOpFn = unsafe extern "win64" fn(*mut u8) -> i32;
    type LockitCtorFn = unsafe extern "win64" fn(*mut u8, i32) -> *mut u8;
    type LockitDtorFn = unsafe extern "win64" fn(*mut u8);

    let mtx_init: MtxInitInSituFn =
        unsafe { std::mem::transmute(resolve_required("msvcp140.dll", "_Mtx_init_in_situ")) };
    let mtx_lock: MtxOpFn =
        unsafe { std::mem::transmute(resolve_required("msvcp140.dll", "_Mtx_lock")) };
    let mtx_trylock: MtxOpFn =
        unsafe { std::mem::transmute(resolve_required("msvcp140.dll", "_Mtx_trylock")) };
    let mtx_unlock: MtxOpFn =
        unsafe { std::mem::transmute(resolve_required("msvcp140.dll", "_Mtx_unlock")) };
    let mtx_destroy: MtxDestroyInSituFn =
        unsafe { std::mem::transmute(resolve_required("msvcp140.dll", "_Mtx_destroy_in_situ")) };
    let lockit_ctor: LockitCtorFn = unsafe {
        std::mem::transmute(resolve_required("msvcp140.dll", "??0_Lockit@std@@QEAA@H@Z"))
    };
    let lockit_dtor: LockitDtorFn =
        unsafe { std::mem::transmute(resolve_required("msvcp140.dll", "??1_Lockit@std@@QEAA@XZ")) };

    assert_eq!(size_of::<MtxBuf>(), 80);
    assert_eq!(size_of::<LockitBuf>(), 4);

    let shared = Arc::new(SharedMtx {
        buf: UnsafeCell::new(MtxBuf([0xAA; 80])),
        counter: AtomicU32::new(0),
    });
    let ptr = shared.buf.get().cast::<u8>();
    unsafe { mtx_init(ptr, 1) };
    assert_eq!(unsafe { mtx_lock(ptr) }, 0);
    assert_eq!(unsafe { mtx_trylock(ptr) }, 3);

    let worker_shared = Arc::clone(&shared);
    let worker = std::thread::spawn(move || {
        let p = worker_shared.buf.get().cast::<u8>();
        assert_eq!(unsafe { mtx_lock(p) }, 0);
        worker_shared.counter.fetch_add(1, Ordering::AcqRel);
        assert_eq!(unsafe { mtx_unlock(p) }, 0);
    });

    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(shared.counter.load(Ordering::Acquire), 0);
    assert_eq!(unsafe { mtx_unlock(ptr) }, 0);
    worker.join().expect("mtx worker panicked");
    assert_eq!(shared.counter.load(Ordering::Acquire), 1);
    unsafe { mtx_destroy(ptr) };

    let mut rec_buf = MtxBuf([0; 80]);
    let rec_ptr = rec_buf.0.as_mut_ptr();
    unsafe { mtx_init(rec_ptr, 0x100) };
    assert_eq!(unsafe { mtx_lock(rec_ptr) }, 0);
    assert_eq!(unsafe { mtx_lock(rec_ptr) }, 0);
    assert_eq!(unsafe { mtx_unlock(rec_ptr) }, 0);
    assert_eq!(unsafe { mtx_unlock(rec_ptr) }, 0);
    unsafe { mtx_destroy(rec_ptr) };

    let mut lockit_a = LockitBuf([0; 4]);
    let mut lockit_b = LockitBuf([0; 4]);
    let ret = unsafe { lockit_ctor(lockit_a.0.as_mut_ptr(), 2) };
    assert_eq!(ret, lockit_a.0.as_mut_ptr());
    assert_eq!(i32::from_ne_bytes(lockit_a.0), 2);
    let ret2 = unsafe { lockit_ctor(lockit_b.0.as_mut_ptr(), 2) };
    assert_eq!(ret2, lockit_b.0.as_mut_ptr());
    unsafe {
        lockit_dtor(lockit_b.0.as_mut_ptr());
        lockit_dtor(lockit_a.0.as_mut_ptr());
    }
}

#[test]
fn resolve_critical_symbols_nonzero() {
    let ordinal_cases: &[(&str, u16)] = &[("ws2_32.dll", 115), ("xaudio2_9.dll", 1)];
    for &(dll, ord) in ordinal_cases {
        let addr = larp_win32_linux::resolve(dll, &ImportSymbol::Ordinal(ord))
            .unwrap_or_else(|| panic!("missing ordinal {dll}!#{ord}"));
        assert_ne!(addr, 0, "zero address for {dll}!#{ord}");
    }

    let named_cases: &[(&str, &str)] = &[
        ("xaudio2_9.dll", "XAudio2Create"),
        ("mfplat.dll", "MFStartup"),
        ("mfreadwrite.dll", "MFCreateSourceReaderFromMediaSource"),
        ("api-ms-win-crt-math-l1-1-0.dll", "sinf"),
        ("api-ms-win-crt-convert-l1-1-0.dll", "strtod"),
        ("api-ms-win-crt-time-l1-1-0.dll", "_time64"),
        ("api-ms-win-crt-locale-l1-1-0.dll", "setlocale"),
        ("api-ms-win-crt-utility-l1-1-0.dll", "qsort"),
        ("api-ms-win-crt-heap-l1-1-0.dll", "malloc"),
        ("api-ms-win-crt-runtime-l1-1-0.dll", "_initterm"),
        (
            "api-ms-win-crt-stdio-l1-1-0.dll",
            "__stdio_common_vsnprintf_s",
        ),
        (
            "api-ms-win-crt-stdio-l1-1-0.dll",
            "__stdio_common_vsnwprintf_s",
        ),
        ("api-ms-win-crt-string-l1-1-0.dll", "wcslen"),
        ("api-ms-win-core-string-l1-1-0.dll", "MultiByteToWideChar"),
        ("api-ms-win-core-handle-l1-1-0.dll", "CloseHandle"),
        ("api-ms-win-core-file-l1-1-0.dll", "CreateFileW"),
        ("api-ms-win-core-namedpipe-l1-2-1.dll", "CreatePipe"),
        ("api-ms-win-core-memory-l1-1-0.dll", "VirtualAlloc"),
        ("api-ms-win-core-heap-l2-1-0.dll", "HeapAlloc"),
        (
            "api-ms-win-core-interlocked-l1-1-0.dll",
            "InitializeSListHead",
        ),
        (
            "api-ms-win-core-profile-l1-1-0.dll",
            "QueryPerformanceCounter",
        ),
        (
            "api-ms-win-core-errorhandling-l1-1-0.dll",
            "AddVectoredExceptionHandler",
        ),
        ("api-ms-win-core-synch-l1-1-0.dll", "WaitForMultipleObjects"),
        (
            "api-ms-win-core-synch-l1-1-0.dll",
            "SleepConditionVariableSRW",
        ),
        ("api-ms-win-core-processthreads-l1-1-0.dll", "TlsAlloc"),
        (
            "api-ms-win-core-processenvironment-l1-1-0.dll",
            "GetCommandLineW",
        ),
        ("msvcp140.dll", "??0ios_base@std@@IEAA@XZ"),
        ("msvcp140.dll", "?_Syserror_map@std@@YAPEBDH@Z"),
        ("msvcp140.dll", "_Mtx_init_in_situ"),
        ("msvcp140.dll", "??0_Lockit@std@@QEAA@H@Z"),
        (
            "msvcp140.dll",
            "??_7?$basic_ios@DU?$char_traits@D@std@@@std@@6B@",
        ),
        (
            "msvcp140.dll",
            "??_7?$basic_ios@_WU?$char_traits@_W@std@@@std@@6B@",
        ),
        ("msvcp140.dll", "??_7ios_base@std@@6B@"),
        ("msvcp140.dll", "?_Id_cnt@id@locale@std@@0HA"),
        (
            "msvcp140.dll",
            "?id@?$codecvt@DDU_Mbstatet@@@std@@2V0locale@2@A",
        ),
        ("msvcp140.dll", "?id@?$ctype@_W@std@@2V0locale@2@A"),
        ("ws2_32.dll", "socket"),
        ("winhttp.dll", "WinHttpOpen"),
        ("bcrypt.dll", "BCryptGenRandom"),
        ("crypt32.dll", "CertOpenSystemStoreW"),
        ("advapi32.dll", "EventRegister"),
        ("ole32.dll", "CoCreateInstance"),
        ("vcruntime140_1.dll", "__CxxFrameHandler4"),
        ("vcruntime140.dll", "__CxxFrameHandler3"),
        ("vcruntime140.dll", "_CxxThrowException"),
        ("user32.dll", "CreateWindowExW"),
        ("ext-ms-win-rtcore-ntuser-window-l1-1-0.dll", "PeekMessageW"),
    ];

    for &(dll, name) in named_cases {
        let _ = resolve_required(dll, name);
    }
}

#[test]
fn spatial_audio_com_lifecycle_and_pacer() {
    #[repr(C, packed)]
    #[derive(Clone, Copy)]
    struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }

    #[repr(C)]
    struct PropVariantBlob {
        vt: u16,
        reserved: [u16; 3],
        cb_size: u32,
        _pad: u32,
        p_data: *const u8,
    }

    #[repr(C)]
    struct SpatialActivationParams {
        object_format: *const WaveFormatEx,
        static_object_type_mask: u32,
        min_dynamic_object_count: u32,
        max_dynamic_object_count: u32,
        category: u32,
        event_handle: isize,
        notify_object: *mut c_void,
    }

    unsafe fn vtbl_fn<F: Copy>(obj: *mut c_void, slot: usize) -> F {
        let vtbl = unsafe { *(obj as *const *const usize) };
        let fn_ptr = unsafe { *vtbl.add(slot) };
        unsafe { std::mem::transmute_copy(&fn_ptr) }
    }

    const S_OK: i32 = 0;
    const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
    const IID_IMM_DEVICE_ENUMERATOR: [u8; 16] = [
        0xD2, 0x64, 0x56, 0xA9, 0x14, 0x96, 0x35, 0x4F, 0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17,
        0xE6,
    ];
    const IID_ISPATIAL_AUDIO_CLIENT: [u8; 16] = [
        0x66, 0xE0, 0xF8, 0xBB, 0xAA, 0xAA, 0xBE, 0x49, 0x9A, 0x4D, 0xFD, 0x2A, 0x85, 0x8E, 0xA2,
        0x7F,
    ];
    const IID_ISPATIAL_AUDIO_CLIENT2: [u8; 16] = [
        0x52, 0xE4, 0xAB, 0xCA, 0x6A, 0xA6, 0xEE, 0x4B, 0xA9, 0x3E, 0xE3, 0x20, 0x46, 0x3F, 0x6A,
        0x53,
    ];
    const IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM: [u8; 16] = [
        0x73, 0xF4, 0xB5, 0xBA, 0x23, 0xB4, 0x7B, 0x47, 0x85, 0xF5, 0xB5, 0xA3, 0x32, 0xA0, 0x41,
        0x53,
    ];
    const IID_IAUDIO_CLOCK: [u8; 16] = [
        0x4F, 0x31, 0x63, 0xCD, 0xBA, 0x3F, 0x1B, 0x4A, 0x81, 0x2C, 0xEF, 0x96, 0x35, 0x87, 0x28,
        0xE7,
    ];

    type QiFn = unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
    type ReleaseFn = unsafe extern "win64" fn(*mut c_void) -> u32;
    type GetDefaultEndpointFn =
        unsafe extern "win64" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32;
    type ActivateFn = unsafe extern "win64" fn(
        *mut c_void,
        *const [u8; 16],
        u32,
        *mut c_void,
        *mut *mut c_void,
    ) -> i32;
    type GetMaskOrCountFn = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;
    type GetEnumFn = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32;
    type GetFormatFn = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut WaveFormatEx) -> i32;
    type GetMaxFrameCountFn =
        unsafe extern "win64" fn(*mut c_void, *const WaveFormatEx, *mut u32) -> i32;
    type IsFormatSupportedFn = unsafe extern "win64" fn(*mut c_void, *const WaveFormatEx) -> i32;
    type ActivateStreamFn = unsafe extern "win64" fn(
        *mut c_void,
        *const c_void,
        *const [u8; 16],
        *mut *mut c_void,
    ) -> i32;
    type IsOffloadFn = unsafe extern "win64" fn(*mut c_void, u32, *mut i32) -> i32;
    type SimpleFn = unsafe extern "win64" fn(*mut c_void) -> i32;
    type BeginUpdateFn = unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32;
    type ActivateObjFn = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    type GetBufferFn = unsafe extern "win64" fn(*mut c_void, *mut *mut u8, *mut u32) -> i32;
    type SetEosFn = unsafe extern "win64" fn(*mut c_void, u32) -> i32;
    type IsActiveFn = unsafe extern "win64" fn(*mut c_void, *mut i32) -> i32;
    type SetPosFn = unsafe extern "win64" fn(*mut c_void, f32, f32, f32) -> i32;
    type SetVolFn = unsafe extern "win64" fn(*mut c_void, f32) -> i32;
    type GetPosFn = unsafe extern "win64" fn(*mut c_void, *mut u64, *mut u64) -> i32;

    unsafe {
        let mut mm_enum: *mut c_void = null_mut();
        assert_eq!(
            larp_win32_linux::audio_media::create_mm_device_enumerator(
                &IID_IMM_DEVICE_ENUMERATOR,
                &mut mm_enum,
            ),
            S_OK
        );
        assert!(!mm_enum.is_null());

        let mut mm_dev: *mut c_void = null_mut();
        let get_default: GetDefaultEndpointFn = vtbl_fn(mm_enum, 4);
        assert_eq!(get_default(mm_enum, 0, 0, &mut mm_dev), S_OK);
        assert!(!mm_dev.is_null());

        let mut sac: *mut c_void = null_mut();
        let activate: ActivateFn = vtbl_fn(mm_dev, 3);
        assert_eq!(
            activate(mm_dev, &IID_ISPATIAL_AUDIO_CLIENT, 1, null_mut(), &mut sac),
            S_OK
        );
        assert!(!sac.is_null());

        let mut sac2: *mut c_void = null_mut();
        let sac_qi: QiFn = vtbl_fn(sac, 0);
        assert_eq!(sac_qi(sac, &IID_ISPATIAL_AUDIO_CLIENT2, &mut sac2), S_OK);
        assert_eq!(sac2, sac);
        let mut offload = -1i32;
        let is_offload: IsOffloadFn = vtbl_fn(sac2, 11);
        assert_eq!(is_offload(sac2, 0, &mut offload), S_OK);
        assert_eq!(offload, 0);
        let sac_rel: ReleaseFn = vtbl_fn(sac, 2);
        assert_eq!(sac_rel(sac2), 1);

        let mut static_mask = 0u32;
        let get_mask: GetMaskOrCountFn = vtbl_fn(sac, 4);
        assert_eq!(get_mask(sac, &mut static_mask), S_OK);
        assert_eq!(static_mask, 0x6);

        let mut max_dyn = 0u32;
        let get_max_dyn: GetMaskOrCountFn = vtbl_fn(sac, 5);
        assert_eq!(get_max_dyn(sac, &mut max_dyn), S_OK);
        assert_eq!(max_dyn, 128);

        let mut fmt_enum: *mut c_void = null_mut();
        let get_enum: GetEnumFn = vtbl_fn(sac, 6);
        assert_eq!(get_enum(sac, &mut fmt_enum), S_OK);
        assert!(!fmt_enum.is_null());

        let mut fmt_count = 0u32;
        let get_count: GetMaskOrCountFn = vtbl_fn(fmt_enum, 3);
        assert_eq!(get_count(fmt_enum, &mut fmt_count), S_OK);
        assert_eq!(fmt_count, 1);

        let mut fmt_ptr: *mut WaveFormatEx = null_mut();
        let get_fmt: GetFormatFn = vtbl_fn(fmt_enum, 4);
        assert_eq!(get_fmt(fmt_enum, 1, &mut fmt_ptr), E_INVALIDARG);
        assert_eq!(get_fmt(fmt_enum, 0, &mut fmt_ptr), S_OK);
        assert!(!fmt_ptr.is_null());
        let fmt = std::ptr::read_unaligned(fmt_ptr);
        assert_eq!({ fmt.w_format_tag }, 3);
        assert_eq!({ fmt.n_channels }, 1);
        assert_eq!({ fmt.n_samples_per_sec }, 48_000);
        assert_eq!({ fmt.n_avg_bytes_per_sec }, 192_000);
        assert_eq!({ fmt.n_block_align }, 4);
        assert_eq!({ fmt.w_bits_per_sample }, 32);

        let mut max_frames = 0u32;
        let get_max_frames: GetMaxFrameCountFn = vtbl_fn(sac, 7);
        assert_eq!(get_max_frames(sac, fmt_ptr, &mut max_frames), S_OK);
        assert_eq!(max_frames, 480);

        let is_supported: IsFormatSupportedFn = vtbl_fn(sac, 8);
        assert_eq!(is_supported(sac, fmt_ptr), S_OK);

        let ev = CreateEventW(null(), 0, 0, null());
        assert_ne!(ev, 0);

        let params = SpatialActivationParams {
            object_format: fmt_ptr,
            static_object_type_mask: 0x6,
            min_dynamic_object_count: 0,
            max_dynamic_object_count: 16,
            category: 11,
            event_handle: ev as isize,
            notify_object: null_mut(),
        };
        let pv = PropVariantBlob {
            vt: 65,
            reserved: [0; 3],
            cb_size: size_of::<SpatialActivationParams>() as u32,
            _pad: 0,
            p_data: (&params as *const SpatialActivationParams).cast(),
        };

        let mut stream: *mut c_void = null_mut();
        let activate_stream: ActivateStreamFn = vtbl_fn(sac, 10);
        assert_eq!(
            activate_stream(
                sac,
                (&pv as *const PropVariantBlob).cast(),
                &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM,
                &mut stream,
            ),
            S_OK
        );
        assert!(!stream.is_null());

        let start: SimpleFn = vtbl_fn(stream, 5);
        assert_eq!(start(stream), S_OK);
        assert_eq!(WaitForSingleObject(ev, 1_000), WAIT_OBJECT_0);

        let mut avail_dyn = 0u32;
        let mut frames_per_buf = 0u32;
        let begin_update: BeginUpdateFn = vtbl_fn(stream, 8);
        assert_eq!(begin_update(stream, &mut avail_dyn, &mut frames_per_buf), S_OK);
        assert_eq!(avail_dyn, 16);
        assert_eq!(frames_per_buf, 480);

        let activate_obj: ActivateObjFn = vtbl_fn(stream, 10);
        let mut obj_fl: *mut c_void = null_mut();
        let mut obj_dyn: *mut c_void = null_mut();
        assert_eq!(activate_obj(stream, 1 << 1, &mut obj_fl), S_OK);
        assert_eq!(activate_obj(stream, 1 << 0, &mut obj_dyn), S_OK);

        let get_buf: GetBufferFn = vtbl_fn(obj_fl, 3);
        let mut buf_fl: *mut u8 = null_mut();
        let mut len_fl = 0u32;
        assert_eq!(get_buf(obj_fl, &mut buf_fl, &mut len_fl), S_OK);
        assert!(!buf_fl.is_null());
        assert_eq!(len_fl, 480 * 4);
        std::slice::from_raw_parts_mut(buf_fl.cast::<f32>(), 480).fill(0.25);

        let mut buf_dyn: *mut u8 = null_mut();
        let mut len_dyn = 0u32;
        assert_eq!(get_buf(obj_dyn, &mut buf_dyn, &mut len_dyn), S_OK);
        assert_eq!(len_dyn, 480 * 4);
        std::slice::from_raw_parts_mut(buf_dyn.cast::<f32>(), 480).fill(0.5);

        let set_pos: SetPosFn = vtbl_fn(obj_dyn, 7);
        let set_vol: SetVolFn = vtbl_fn(obj_dyn, 8);
        assert_eq!(set_pos(obj_dyn, 1.0, 0.0, -1.0), S_OK);
        assert_eq!(set_vol(obj_dyn, 0.75), S_OK);

        let is_active: IsActiveFn = vtbl_fn(obj_dyn, 5);
        let mut active = 0i32;
        assert_eq!(is_active(obj_dyn, &mut active), S_OK);
        assert_eq!(active, 1);

        let get_avail: GetMaskOrCountFn = vtbl_fn(stream, 3);
        assert_eq!(get_avail(stream, &mut avail_dyn), S_OK);
        assert_eq!(avail_dyn, 15);

        let set_eos: SetEosFn = vtbl_fn(obj_dyn, 4);
        assert_eq!(set_eos(obj_dyn, 480), S_OK);
        assert_eq!(is_active(obj_dyn, &mut active), S_OK);
        assert_eq!(active, 0);

        let end_update: SimpleFn = vtbl_fn(stream, 9);
        assert_eq!(end_update(stream), S_OK);
        assert_eq!(get_avail(stream, &mut avail_dyn), S_OK);
        assert_eq!(avail_dyn, 16);

        let get_service: QiFn = vtbl_fn(stream, 4);
        let mut clk: *mut c_void = null_mut();
        assert_eq!(get_service(stream, &IID_IAUDIO_CLOCK, &mut clk), S_OK);
        let get_pos: GetPosFn = vtbl_fn(clk, 4);
        let mut pos = 0u64;
        assert_eq!(get_pos(clk, &mut pos, null_mut()), S_OK);
        assert_eq!(pos, 480);
        let clk_rel: ReleaseFn = vtbl_fn(clk, 2);
        assert_eq!(clk_rel(clk), 0);

        let stop: SimpleFn = vtbl_fn(stream, 6);
        assert_eq!(stop(stream), S_OK);

        let obj_rel: ReleaseFn = vtbl_fn(obj_fl, 2);
        assert_eq!(obj_rel(obj_dyn), 0);
        assert_eq!(obj_rel(obj_fl), 0);
        let stream_rel: ReleaseFn = vtbl_fn(stream, 2);
        assert_eq!(stream_rel(stream), 0);
        let fmt_rel: ReleaseFn = vtbl_fn(fmt_enum, 2);
        assert_eq!(fmt_rel(fmt_enum), 0);
        assert_eq!(sac_rel(sac), 0);
        let dev_rel: ReleaseFn = vtbl_fn(mm_dev, 2);
        assert_eq!(dev_rel(mm_dev), 0);
        let enum_rel: ReleaseFn = vtbl_fn(mm_enum, 2);
        assert_eq!(enum_rel(mm_enum), 0);
        assert_eq!(CloseHandle(ev), 1);
    }
}

#[test]
fn critical_section_contended_no_deadlock() {
    use larp_win32_linux::kernel_sync::{
        CriticalSection, DeleteCriticalSection, EnterCriticalSection,
        InitializeCriticalSectionAndSpinCount, LeaveCriticalSection,
    };
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct SyncCs(CriticalSection);
    unsafe impl Send for SyncCs {}
    unsafe impl Sync for SyncCs {}

    let cs = Arc::new(SyncCs(unsafe { std::mem::zeroed() }));
    unsafe {
        InitializeCriticalSectionAndSpinCount(&cs.0 as *const _ as *mut CriticalSection, 0);
    }
    let counter = Arc::new(AtomicUsize::new(0));
    let mut joins = Vec::new();
    for _ in 0..4 {
        let cs = Arc::clone(&cs);
        let counter = Arc::clone(&counter);
        joins.push(std::thread::spawn(move || {
            for _ in 0..1000 {
                unsafe { EnterCriticalSection(&cs.0 as *const _ as *mut CriticalSection) };
                let v = counter.load(Ordering::Relaxed);
                counter.store(v + 1, Ordering::Relaxed);
                unsafe { LeaveCriticalSection(&cs.0 as *const _ as *mut CriticalSection) };
            }
        }));
    }
    for j in joins {
        j.join().unwrap();
    }
    assert_eq!(counter.load(Ordering::Acquire), 4000);
    unsafe { DeleteCriticalSection(&cs.0 as *const _ as *mut CriticalSection) };
}

#[test]
fn wait_on_address_colliding_bucket_wakes_single() {
    use larp_win32_linux::kernel_sync::{WaitOnAddress, WakeByAddressSingle};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    let slots: Arc<Vec<AtomicU32>> = Arc::new((0..512).map(|_| AtomicU32::new(0)).collect());
    let s1 = Arc::clone(&slots);
    let t1 = std::thread::spawn(move || {
        let expected = 0u32;
        unsafe {
            WaitOnAddress(
                (&s1[0] as *const AtomicU32).cast(),
                (&expected as *const u32).cast(),
                4,
                2_000,
            )
        }
    });
    let s2 = Arc::clone(&slots);
    let t2 = std::thread::spawn(move || {
        let expected = 0u32;
        unsafe {
            WaitOnAddress(
                (&s2[256] as *const AtomicU32).cast(),
                (&expected as *const u32).cast(),
                4,
                2_000,
            )
        }
    });
    std::thread::sleep(std::time::Duration::from_millis(30));
    slots[256].store(1, Ordering::Release);
    unsafe { WakeByAddressSingle((&slots[256] as *const AtomicU32).cast()) };
    assert_eq!(t2.join().unwrap(), 1);
    slots[0].store(1, Ordering::Release);
    unsafe { WakeByAddressSingle((&slots[0] as *const AtomicU32).cast()) };
    assert_eq!(t1.join().unwrap(), 1);
}

#[test]
fn wait_for_multiple_objects_wait_all_atomic() {
    let e1 = unsafe { CreateEventW(null(), 0, 1, null()) };
    let e2 = unsafe { CreateEventW(null(), 1, 0, null()) };
    assert_ne!(e1, 0);
    assert_ne!(e2, 0);

    let waiter = std::thread::spawn(move || {
        let hs = [e1, e2];
        unsafe { WaitForMultipleObjects(2, hs.as_ptr(), 1, 2_000) }
    });
    std::thread::sleep(std::time::Duration::from_millis(40));
    assert_eq!(unsafe { SetEvent(e2) }, 1);
    assert_eq!(waiter.join().unwrap(), WAIT_OBJECT_0);
    assert_eq!(unsafe { WaitForSingleObject(e1, 0) }, WAIT_TIMEOUT);
    assert_eq!(unsafe { CloseHandle(e1) }, 1);
    assert_eq!(unsafe { CloseHandle(e2) }, 1);
}

#[test]
fn overlapped_read_file_signals_event() {
    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: *mut c_void,
    }
    type CreateFileWFn = unsafe extern "win64" fn(
        *const u16,
        u32,
        u32,
        *const c_void,
        u32,
        u32,
        *mut c_void,
    ) -> *mut c_void;
    type ReadFileFn = unsafe extern "win64" fn(
        *mut c_void,
        *mut u8,
        u32,
        *mut u32,
        *mut Overlapped,
    ) -> i32;

    let path = std::env::temp_dir().join(format!("larp_ovl_test_{}.bin", std::process::id()));
    std::fs::write(&path, b"hello_overlapped").unwrap();
    let wide: Vec<u16> = path
        .to_string_lossy()
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();

    let create_file: CreateFileWFn = unsafe {
        std::mem::transmute(larp_win32_linux::kernel_fs::resolve("CreateFileW").unwrap())
    };
    let read_file: ReadFileFn = unsafe {
        std::mem::transmute(larp_win32_linux::kernel_fs::resolve("ReadFile").unwrap())
    };
    let fh = unsafe {
        create_file(
            wide.as_ptr(),
            0x8000_0000,
            1,
            null(),
            3,
            0x80,
            null_mut(),
        )
    };
    assert_ne!(fh as usize, usize::MAX);

    let ev = unsafe { CreateEventW(null(), 1, 0, null()) };
    assert_ne!(ev, 0);
    let mut ov = Overlapped {
        internal: 0,
        internal_high: 0,
        offset: 6,
        offset_high: 0,
        h_event: ev as *mut c_void,
    };
    let mut buf = [0u8; 10];
    let mut read = 0u32;
    assert_eq!(unsafe { read_file(fh, buf.as_mut_ptr(), 10, &mut read, &mut ov) }, 1);
    assert_eq!(read, 10);
    assert_eq!(&buf, b"overlapped");
    assert_eq!(unsafe { WaitForSingleObject(ev, 0) }, WAIT_OBJECT_0);

    assert_eq!(unsafe { CloseHandle(ev) }, 1);
    assert_eq!(unsafe { CloseHandle(fh as usize) }, 1);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn beginthreadex_sets_teb_and_returns_waitable_handle() {
    type BeginThreadExFn = unsafe extern "win64" fn(
        *mut c_void,
        u32,
        Option<unsafe extern "win64" fn(*mut c_void) -> u32>,
        *mut c_void,
        u32,
        *mut u32,
    ) -> usize;
    type GetExitCodeThreadFn = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;

    unsafe extern "win64" fn worker(arg: *mut c_void) -> u32 {
        larp_loader::linux::teb::set_last_error(0x1337);
        assert_eq!(larp_loader::linux::teb::get_last_error(), 0x1337);
        assert!(larp_loader::linux::teb::current_teb().is_some());
        arg as usize as u32
    }

    let beginthreadex: BeginThreadExFn = unsafe {
        std::mem::transmute(larp_win32_linux::crt_runtime::resolve("_beginthreadex").unwrap())
    };
    let get_exit_code: GetExitCodeThreadFn = unsafe {
        std::mem::transmute(
            larp_win32_linux::kernel_thread::resolve("GetExitCodeThread").unwrap(),
        )
    };

    let mut tid = 0u32;
    let h = unsafe { beginthreadex(null_mut(), 0, Some(worker), 42usize as *mut c_void, 0, &mut tid) };
    assert_ne!(h, 0);
    assert_ne!(tid, 0);
    assert_eq!(unsafe { WaitForSingleObject(h, 5_000) }, WAIT_OBJECT_0);
    let mut code = 0u32;
    assert_eq!(unsafe { get_exit_code(h as *mut c_void, &mut code) }, 1);
    assert_eq!(code, 42);
    assert_eq!(unsafe { CloseHandle(h) }, 1);
}

#[test]
fn virtual_alloc_mem_reset_releases_rss() {
    use larp_win32_linux::kernel_mem::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEM_RESET, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    let len = 64 * 1024;
    let ptr = unsafe { VirtualAlloc(null_mut(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!ptr.is_null());
    let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u8>(), len) };
    slice.fill(0xAB);
    assert_eq!(slice[0], 0xAB);

    let reset = unsafe { VirtualAlloc(ptr, len, MEM_RESET, PAGE_READWRITE) };
    assert_eq!(reset, ptr);
    assert_eq!(slice[0], 0);
    assert_eq!(slice[len - 1], 0);
    assert_eq!(unsafe { VirtualFree(ptr, 0, MEM_RELEASE) }, 1);
}

#[test]
fn threadpool_worker_initializes_teb_and_gs() {
    type TpWorkCb = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void);
    type CreateTpWorkFn = unsafe extern "win64" fn(Option<TpWorkCb>, *mut c_void, *mut c_void) -> *mut c_void;
    type SubmitTpWorkFn = unsafe extern "win64" fn(*mut c_void);
    type WaitTpWorkFn = unsafe extern "win64" fn(*mut c_void, i32);
    type CloseTpWorkFn = unsafe extern "win64" fn(*mut c_void);

    unsafe extern "win64" fn cb(_inst: *mut c_void, ctx: *mut c_void, _work: *mut c_void) {
        let out = unsafe { &*(ctx as *const AtomicU32) };
        let teb = larp_loader::linux::teb::current_teb().expect("worker TEB must be initialized");
        let gs_self: usize;
        unsafe {
            std::arch::asm!("mov {}, gs:[0x30]", out(reg) gs_self, options(nostack, readonly));
        }
        assert_eq!(gs_self, teb as usize);
        assert_ne!(gs_self, 0);
        out.store(1, Ordering::Release);
    }

    let create: CreateTpWorkFn = unsafe {
        std::mem::transmute(larp_win32_linux::kernel_thread::resolve("CreateThreadpoolWork").unwrap())
    };
    let submit: SubmitTpWorkFn = unsafe {
        std::mem::transmute(larp_win32_linux::kernel_thread::resolve("SubmitThreadpoolWork").unwrap())
    };
    let wait: WaitTpWorkFn = unsafe {
        std::mem::transmute(
            larp_win32_linux::kernel_thread::resolve("WaitForThreadpoolWorkCallbacks").unwrap(),
        )
    };
    let close: CloseTpWorkFn = unsafe {
        std::mem::transmute(larp_win32_linux::kernel_thread::resolve("CloseThreadpoolWork").unwrap())
    };

    let done = AtomicU32::new(0);
    let work = unsafe { create(Some(cb), (&done as *const AtomicU32).cast_mut().cast(), null_mut()) };
    assert!(!work.is_null());
    unsafe {
        submit(work);
        wait(work, 0);
        close(work);
    }
    assert_eq!(done.load(Ordering::Acquire), 1);
}

#[test]
fn local_free_get_thread_description_succeeds() {
    type GetCurrentThreadFn = unsafe extern "win64" fn() -> *mut c_void;
    type SetDescFn = unsafe extern "win64" fn(*mut c_void, *const u16) -> i32;
    type GetDescFn = unsafe extern "win64" fn(*mut c_void, *mut *mut u16) -> i32;

    let cur_thread: GetCurrentThreadFn = unsafe {
        std::mem::transmute(larp_win32_linux::kernel_thread::resolve("GetCurrentThread").unwrap())
    };
    let set_desc: SetDescFn = unsafe {
        std::mem::transmute(larp_win32_linux::kernel_thread::resolve("SetThreadDescription").unwrap())
    };
    let get_desc: GetDescFn = unsafe {
        std::mem::transmute(larp_win32_linux::kernel_thread::resolve("GetThreadDescription").unwrap())
    };

    let name: Vec<u16> = "audit-thr".encode_utf16().chain(std::iter::once(0)).collect();
    let h = unsafe { cur_thread() };
    assert_eq!(unsafe { set_desc(h, name.as_ptr()) }, 0);
    let mut out: *mut u16 = null_mut();
    assert_eq!(unsafe { get_desc(h, &mut out) }, 0);
    assert!(!out.is_null());
    let mut len = 0usize;
    while unsafe { *out.add(len) } != 0 {
        len += 1;
    }
    let got = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(out, len) });
    assert_eq!(got, "audit-thr");
    assert!(unsafe { larp_win32_linux::kernel_mem::LocalFree(out.cast()) }.is_null());
}

#[test]
fn msvcp_recursive_mutex_cnd_wait_does_not_deadlock() {
    use larp_win32_linux::msvcp_sync::{CndInternalImp, MtxInternalImp};

    type MtxInitFn = unsafe extern "win64" fn(*mut MtxInternalImp, i32);
    type MtxLockFn = unsafe extern "win64" fn(*mut MtxInternalImp) -> i32;
    type MtxUnlockFn = unsafe extern "win64" fn(*mut MtxInternalImp) -> i32;
    type CndInitFn = unsafe extern "win64" fn(*mut CndInternalImp);
    type CndWaitFn = unsafe extern "win64" fn(*mut CndInternalImp, *mut MtxInternalImp) -> i32;
    type CndSignalFn = unsafe extern "win64" fn(*mut CndInternalImp) -> i32;

    let mtx_init: MtxInitFn = unsafe {
        std::mem::transmute(larp_win32_linux::msvcp_sync::resolve("_Mtx_init_in_situ").unwrap())
    };
    let mtx_lock: MtxLockFn = unsafe {
        std::mem::transmute(larp_win32_linux::msvcp_sync::resolve("_Mtx_lock").unwrap())
    };
    let mtx_unlock: MtxUnlockFn = unsafe {
        std::mem::transmute(larp_win32_linux::msvcp_sync::resolve("_Mtx_unlock").unwrap())
    };
    let cnd_init: CndInitFn = unsafe {
        std::mem::transmute(larp_win32_linux::msvcp_sync::resolve("_Cnd_init_in_situ").unwrap())
    };
    let cnd_wait: CndWaitFn = unsafe {
        std::mem::transmute(larp_win32_linux::msvcp_sync::resolve("_Cnd_wait").unwrap())
    };
    let cnd_signal: CndSignalFn = unsafe {
        std::mem::transmute(larp_win32_linux::msvcp_sync::resolve("_Cnd_signal").unwrap())
    };

    let mtx = Box::into_raw(Box::new(unsafe { std::mem::zeroed::<MtxInternalImp>() }));
    let cnd = Box::into_raw(Box::new(unsafe { std::mem::zeroed::<CndInternalImp>() }));
    unsafe {
        mtx_init(mtx, 0x100);
        cnd_init(cnd);
        assert_eq!(mtx_lock(mtx), 0);
        assert_eq!(mtx_lock(mtx), 0);
    }
    let mtx_addr = mtx as usize;
    let cnd_addr = cnd as usize;
    let t = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(20));
        unsafe {
            assert_eq!(mtx_lock(mtx_addr as *mut MtxInternalImp), 0);
            assert_eq!(cnd_signal(cnd_addr as *mut CndInternalImp), 0);
            assert_eq!(mtx_unlock(mtx_addr as *mut MtxInternalImp), 0);
        }
    });
    assert_eq!(unsafe { cnd_wait(cnd, mtx) }, 0);
    unsafe {
        assert_eq!((*mtx).count.load(Ordering::Relaxed), 2);
        assert_eq!(mtx_unlock(mtx), 0);
        assert_eq!(mtx_unlock(mtx), 0);
    }
    t.join().unwrap();
    unsafe {
        drop(Box::from_raw(mtx));
        drop(Box::from_raw(cnd));
    }
}

#[test]
fn waitable_timer_set_and_wait_single() {
    use larp_win32_linux::kernel_sync::{CreateWaitableTimerW, SetWaitableTimer};

    let timer = unsafe { CreateWaitableTimerW(null(), 1, null()) };
    assert_ne!(timer, 0);
    let due_100ns: i64 = -200_000;
    assert_eq!(
        unsafe { SetWaitableTimer(timer, &due_100ns, 0, null(), null_mut(), 0) },
        1
    );
    assert_eq!(unsafe { WaitForSingleObject(timer, 2_000) }, WAIT_OBJECT_0);
    assert_eq!(unsafe { CloseHandle(timer) }, 1);
}

#[test]
fn xaudio2_multi_quantum_pacing() {
    #[repr(C, packed)]
    struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }
    #[repr(C)]
    struct XAudio2Buffer {
        flags: u32,
        audio_bytes: u32,
        p_audio_data: *const u8,
        play_begin: u32,
        play_length: u32,
        loop_begin: u32,
        loop_length: u32,
        loop_count: u32,
        p_context: *mut c_void,
    }
    #[repr(C)]
    struct XAudio2VoiceState {
        p_current_buffer_context: *mut c_void,
        buffers_queued: u32,
        samples_played: u64,
    }
    #[repr(C)]
    struct VoiceCbVtbl {
        on_pass_start: unsafe extern "win64" fn(*mut c_void, u32),
        on_pass_end: unsafe extern "win64" fn(*mut c_void),
        on_stream_end: unsafe extern "win64" fn(*mut c_void),
        on_buffer_start: unsafe extern "win64" fn(*mut c_void, *mut c_void),
        on_buffer_end: unsafe extern "win64" fn(*mut c_void, *mut c_void),
        on_loop_end: unsafe extern "win64" fn(*mut c_void, *mut c_void),
        on_voice_error: unsafe extern "win64" fn(*mut c_void, *mut c_void, i32),
    }
    #[repr(C)]
    struct VoiceCb {
        vtbl: *const VoiceCbVtbl,
        starts: AtomicU32,
        ends: AtomicU32,
    }

    unsafe extern "win64" fn noop_u32(_: *mut c_void, _: u32) {}
    unsafe extern "win64" fn noop0(_: *mut c_void) {}
    unsafe extern "win64" fn noop_err(_: *mut c_void, _: *mut c_void, _: i32) {}
    unsafe extern "win64" fn on_start(this: *mut c_void, _: *mut c_void) {
        unsafe { &*(this as *const VoiceCb) }.starts.fetch_add(1, Ordering::AcqRel);
    }
    unsafe extern "win64" fn on_end(this: *mut c_void, _: *mut c_void) {
        unsafe { &*(this as *const VoiceCb) }.ends.fetch_add(1, Ordering::AcqRel);
    }
    static CB_VTBL: VoiceCbVtbl = VoiceCbVtbl {
        on_pass_start: noop_u32,
        on_pass_end: noop0,
        on_stream_end: noop0,
        on_buffer_start: on_start,
        on_buffer_end: on_end,
        on_loop_end: on_start,
        on_voice_error: noop_err,
    };

    type XAudio2CreateFn = unsafe extern "win64" fn(*mut *mut c_void, u32, u32) -> i32;
    let create_xa2: XAudio2CreateFn = unsafe {
        std::mem::transmute(
            larp_win32_linux::audio_media::resolve(
                "xaudio2_9.dll",
                &larp_pe::ImportSymbol::Name {
                    hint: 0,
                    name: "XAudio2Create".to_owned(),
                },
            )
            .unwrap(),
        )
    };
    let mut xa2: *mut c_void = null_mut();
    assert_eq!(unsafe { create_xa2(&mut xa2, 0, 0) }, 0);
    assert!(!xa2.is_null());

    let xa2_vtbl = unsafe { *(xa2 as *const *const *const c_void) };
    let create_src: unsafe extern "win64" fn(
        *mut c_void,
        *mut *mut c_void,
        *const WaveFormatEx,
        u32,
        f32,
        *mut c_void,
        *const c_void,
        *const c_void,
    ) -> i32 = unsafe { std::mem::transmute(*xa2_vtbl.add(7)) };
    let release_xa2: unsafe extern "win64" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(*xa2_vtbl.add(2)) };

    let fmt = WaveFormatEx {
        w_format_tag: 1,
        n_channels: 2,
        n_samples_per_sec: 48_000,
        n_avg_bytes_per_sec: 48_000 * 4,
        n_block_align: 4,
        w_bits_per_sample: 16,
        cb_size: 0,
    };
    let cb = Box::new(VoiceCb {
        vtbl: &CB_VTBL,
        starts: AtomicU32::new(0),
        ends: AtomicU32::new(0),
    });
    let cb_ptr = (&*cb as *const VoiceCb) as *mut c_void;
    let mut voice: *mut c_void = null_mut();
    assert_eq!(
        unsafe { create_src(xa2, &mut voice, &fmt, 0, 2.0, cb_ptr, null(), null()) },
        0
    );
    assert!(!voice.is_null());

    let v_vtbl = unsafe { *(voice as *const *const *const c_void) };
    let sv_destroy: unsafe extern "win64" fn(*mut c_void) =
        unsafe { std::mem::transmute(*v_vtbl.add(18)) };
    let sv_start: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32 =
        unsafe { std::mem::transmute(*v_vtbl.add(19)) };
    let sv_submit: unsafe extern "win64" fn(*mut c_void, *const XAudio2Buffer, *const c_void) -> i32 =
        unsafe { std::mem::transmute(*v_vtbl.add(21)) };
    let sv_get_state: unsafe extern "win64" fn(*mut c_void, *mut XAudio2VoiceState, u32) =
        unsafe { std::mem::transmute(*v_vtbl.add(25)) };

    let frames = 2048usize;
    let pcm = vec![0u8; frames * 4];
    let buf = XAudio2Buffer {
        flags: 0,
        audio_bytes: pcm.len() as u32,
        p_audio_data: pcm.as_ptr(),
        play_begin: 0,
        play_length: 0,
        loop_begin: 0,
        loop_length: 0,
        loop_count: 0,
        p_context: 0x1234usize as *mut c_void,
    };
    assert_eq!(unsafe { sv_submit(voice, &buf, null()) }, 0);
    assert_eq!(unsafe { sv_start(voice, 0, 0) }, 0);

    std::thread::sleep(std::time::Duration::from_millis(8));
    assert_eq!(cb.starts.load(Ordering::Acquire), 1);
    assert_eq!(cb.ends.load(Ordering::Acquire), 0);

    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
    while cb.ends.load(Ordering::Acquire) == 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let mut st = XAudio2VoiceState {
        p_current_buffer_context: null_mut(),
        buffers_queued: 99,
        samples_played: 0,
    };
    unsafe { sv_get_state(voice, &mut st, 0) };
    assert_eq!(cb.starts.load(Ordering::Acquire), 1);
    assert_eq!(cb.ends.load(Ordering::Acquire), 1);
    assert_eq!(st.samples_played, frames as u64);
    assert_eq!(st.buffers_queued, 0);

    unsafe {
        sv_destroy(voice);
        release_xa2(xa2);
    }
    drop(cb);
}

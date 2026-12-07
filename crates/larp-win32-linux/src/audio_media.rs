use std::collections::VecDeque;
use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::thread::JoinHandle;
use std::time::Duration;

const S_OK: i32 = 0;
const S_FALSE: i32 = 1;
const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
const E_POINTER: i32 = 0x8000_4003u32 as i32;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const E_FAIL: i32 = 0x8000_4005u32 as i32;
const MF_E_UNSUPPORTED_BYTESTREAM_TYPE: i32 = 0xC00D_36C4u32 as i32;

const SDL_INIT_AUDIO: u32 = 0x0000_0010;
const SDL_AUDIO_S16: u32 = 0x8010;
const SDL_AUDIO_F32: u32 = 0x8120;
const SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK: u32 = 0xFFFF_FFFF;

const IID_IUNKNOWN: [u8; 16] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46,
];
const IID_IMM_DEVICE_ENUMERATOR: [u8; 16] = [
    0xD2, 0x64, 0x56, 0xA9, 0x14, 0x96, 0x35, 0x4F, 0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6,
];
const IID_IAUDIO_CLIENT: [u8; 16] = [
    0x4C, 0xAD, 0xB9, 0x1C, 0xFA, 0xDB, 0x32, 0x4C, 0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2,
];
const IID_IAUDIO_CLIENT2: [u8; 16] = [
    0xCD, 0x78, 0x67, 0x72, 0x0A, 0xF6, 0xDA, 0x4E, 0x82, 0xDE, 0xE4, 0x76, 0x10, 0xCD, 0x78, 0xAA,
];
const IID_IAUDIO_CLIENT3: [u8; 16] = [
    0x07, 0xEE, 0xD4, 0x7E, 0x67, 0x8E, 0xD4, 0x4C, 0x8C, 0x1A, 0x2B, 0x7A, 0x59, 0x87, 0xAD, 0x42,
];
const IID_IAUDIO_RENDER_CLIENT: [u8; 16] = [
    0xFC, 0xAC, 0x94, 0xF2, 0x46, 0x31, 0x83, 0x44, 0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2,
];
const IID_IAUDIO_CLOCK: [u8; 16] = [
    0x4F, 0x31, 0x63, 0xCD, 0xBA, 0x3F, 0x1B, 0x4A, 0x81, 0x2C, 0xEF, 0x96, 0x35, 0x87, 0x28, 0xE7,
];
const IID_ISPATIAL_AUDIO_CLIENT: [u8; 16] = [
    0x66, 0xE0, 0xF8, 0xBB, 0xAA, 0xAA, 0xBE, 0x49, 0x9A, 0x4D, 0xFD, 0x2A, 0x85, 0x8E, 0xA2, 0x7F,
];
const IID_ISPATIAL_AUDIO_CLIENT2: [u8; 16] = [
    0x52, 0xE4, 0xAB, 0xCA, 0x6A, 0xA6, 0xEE, 0x4B, 0xA9, 0x3E, 0xE3, 0x20, 0x46, 0x3F, 0x6A, 0x53,
];
const IID_IAUDIO_FORMAT_ENUMERATOR: [u8; 16] = [
    0xD3, 0xA8, 0xBA, 0xDC, 0xC1, 0x82, 0x82, 0x43, 0xAB, 0x01, 0x43, 0xE2, 0x7D, 0x44, 0xD5, 0xA1,
];
const IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE: [u8; 16] = [
    0x03, 0xF4, 0xAA, 0xFE, 0xD8, 0xC1, 0x0D, 0x45, 0xAA, 0x05, 0xE0, 0xCC, 0xEE, 0x75, 0x02, 0xA8,
];
const IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM: [u8; 16] = [
    0x73, 0xF4, 0xB5, 0xBA, 0x23, 0xB4, 0x7B, 0x47, 0x85, 0xF5, 0xB5, 0xA3, 0x32, 0xA0, 0x41, 0x53,
];
const IID_ISPATIAL_AUDIO_OBJECT_BASE: [u8; 16] = [
    0xF2, 0xB8, 0xE0, 0xCC, 0x4D, 0x8D, 0xFB, 0x4E, 0xA8, 0xCF, 0x3D, 0x6E, 0xCF, 0x1C, 0x30, 0xE0,
];
const IID_ISPATIAL_AUDIO_OBJECT: [u8; 16] = [
    0x67, 0x89, 0xE2, 0xDD, 0x1B, 0x52, 0xE5, 0x46, 0x8F, 0x00, 0xBD, 0x6F, 0x2B, 0xC8, 0xAB, 0x1D,
];
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

#[repr(C)]
#[derive(Clone, Copy)]
struct SdlAudioSpec {
    format: u32,
    channels: c_int,
    freq: c_int,
}

struct SdlAudioApi {
    init_subsystem: unsafe extern "C" fn(u32) -> bool,
    open_audio_device_stream:
        unsafe extern "C" fn(u32, *const SdlAudioSpec, *const c_void, *mut c_void) -> *mut c_void,
    put_audio_stream_data: unsafe extern "C" fn(*mut c_void, *const c_void, c_int) -> bool,
    get_audio_stream_queued: unsafe extern "C" fn(*mut c_void) -> c_int,
    clear_audio_stream: unsafe extern "C" fn(*mut c_void) -> bool,
    pause_audio_stream_device: unsafe extern "C" fn(*mut c_void) -> bool,
    resume_audio_stream_device: unsafe extern "C" fn(*mut c_void) -> bool,
    destroy_audio_stream: unsafe extern "C" fn(*mut c_void),
}

unsafe impl Send for SdlAudioApi {}
unsafe impl Sync for SdlAudioApi {}

static SDL_AUDIO: OnceLock<Option<SdlAudioApi>> = OnceLock::new();
static SDL_AUDIO_READY: AtomicBool = AtomicBool::new(false);

fn load_sdl_audio() -> Option<&'static SdlAudioApi> {
    SDL_AUDIO
        .get_or_init(|| unsafe {
            let candidates = [
                c"libSDL3.so.0",
                c"/usr/lib/libSDL3.so.0",
                c"libSDL3.so",
                c"/usr/lib/libSDL3.so",
            ];
            let mut handle = ptr::null_mut();
            for name in candidates {
                handle = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if !handle.is_null() {
                    break;
                }
            }
            if handle.is_null() {
                return None;
            }
            macro_rules! sym {
                ($name:literal, $ty:ty) => {{
                    let p = libc::dlsym(handle, concat!($name, "\0").as_ptr().cast());
                    if p.is_null() {
                        return None;
                    }
                    std::mem::transmute::<*mut c_void, $ty>(p)
                }};
            }
            Some(SdlAudioApi {
                init_subsystem: sym!("SDL_InitSubSystem", unsafe extern "C" fn(u32) -> bool),
                open_audio_device_stream: sym!(
                    "SDL_OpenAudioDeviceStream",
                    unsafe extern "C" fn(
                        u32,
                        *const SdlAudioSpec,
                        *const c_void,
                        *mut c_void,
                    ) -> *mut c_void
                ),
                put_audio_stream_data: sym!(
                    "SDL_PutAudioStreamData",
                    unsafe extern "C" fn(*mut c_void, *const c_void, c_int) -> bool
                ),
                get_audio_stream_queued: sym!(
                    "SDL_GetAudioStreamQueued",
                    unsafe extern "C" fn(*mut c_void) -> c_int
                ),
                clear_audio_stream: sym!(
                    "SDL_ClearAudioStream",
                    unsafe extern "C" fn(*mut c_void) -> bool
                ),
                pause_audio_stream_device: sym!(
                    "SDL_PauseAudioStreamDevice",
                    unsafe extern "C" fn(*mut c_void) -> bool
                ),
                resume_audio_stream_device: sym!(
                    "SDL_ResumeAudioStreamDevice",
                    unsafe extern "C" fn(*mut c_void) -> bool
                ),
                destroy_audio_stream: sym!(
                    "SDL_DestroyAudioStream",
                    unsafe extern "C" fn(*mut c_void)
                ),
            })
        })
        .as_ref()
}

fn ensure_sdl_audio() -> Option<&'static SdlAudioApi> {
    let api = load_sdl_audio()?;
    if SDL_AUDIO_READY.load(Ordering::Acquire) {
        return Some(api);
    }
    if unsafe { (api.init_subsystem)(SDL_INIT_AUDIO) } {
        SDL_AUDIO_READY.store(true, Ordering::Release);
        Some(api)
    } else {
        None
    }
}

fn open_sdl_stream(sample_rate: u32, channels: u16, is_float: bool) -> *mut c_void {
    let Some(api) = ensure_sdl_audio() else {
        return ptr::null_mut();
    };
    let spec = SdlAudioSpec {
        format: if is_float {
            SDL_AUDIO_F32
        } else {
            SDL_AUDIO_S16
        },
        channels: (channels.max(1)) as c_int,
        freq: (sample_rate.max(8000)) as c_int,
    };
    let stream = unsafe {
        (api.open_audio_device_stream)(
            SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK,
            &spec,
            ptr::null(),
            ptr::null_mut(),
        )
    };
    if !stream.is_null() {
        let _ = unsafe { (api.resume_audio_stream_device)(stream) };
    }
    stream
}

fn signal_win32_event(handle: isize) {
    if handle == 0 || handle == -1 {
        return;
    }
    if let Some(addr) = crate::kernel_sync::resolve("SetEvent") {
        let set_event: unsafe extern "win64" fn(isize) -> i32 =
            unsafe { std::mem::transmute(addr) };
        let _ = unsafe { set_event(handle) };
    }
}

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

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct WaveFormatExtensible {
    format: WaveFormatEx,
    valid_bits_per_sample: u16,
    dw_channel_mask: u32,
    sub_format: [u8; 16],
}

#[repr(C)]
struct MmDeviceEnumeratorVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    enum_audio_endpoints: unsafe extern "win64" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32,
    get_default_audio_endpoint:
        unsafe extern "win64" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32,
    get_device: unsafe extern "win64" fn(*mut c_void, *const u16, *mut *mut c_void) -> i32,
    register_endpoint_notification_callback:
        unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32,
    unregister_endpoint_notification_callback:
        unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32,
}

#[repr(C)]
struct MmDeviceEnumeratorObj {
    vtbl: *const MmDeviceEnumeratorVtbl,
    refs: AtomicU32,
}

static MM_DEVICE_ENUMERATOR_VTBL: MmDeviceEnumeratorVtbl = MmDeviceEnumeratorVtbl {
    query_interface: mm_enum_qi,
    add_ref: mm_enum_add_ref,
    release: mm_enum_release,
    enum_audio_endpoints: mm_enum_endpoints,
    get_default_audio_endpoint: mm_enum_get_default,
    get_device: mm_enum_get_device,
    register_endpoint_notification_callback: mm_enum_reg_cb,
    unregister_endpoint_notification_callback: mm_enum_unreg_cb,
};

unsafe extern "win64" fn mm_enum_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if riid.is_null() {
        unsafe { *ppv = ptr::null_mut() };
        return E_NOINTERFACE;
    }
    let id = unsafe { *riid };
    if id == IID_IUNKNOWN || id == IID_IMM_DEVICE_ENUMERATOR {
        unsafe {
            *ppv = this;
            mm_enum_add_ref(this);
        }
        S_OK
    } else {
        unsafe { *ppv = ptr::null_mut() };
        E_NOINTERFACE
    }
}

unsafe extern "win64" fn mm_enum_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const MmDeviceEnumeratorObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "win64" fn mm_enum_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const MmDeviceEnumeratorObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut MmDeviceEnumeratorObj) });
    }
    prev - 1
}

unsafe extern "win64" fn mm_enum_endpoints(
    _this: *mut c_void,
    _data_flow: u32,
    _state_mask: u32,
    pp_devices: *mut *mut c_void,
) -> i32 {
    if pp_devices.is_null() {
        return E_POINTER;
    }
    let obj = Box::new(MmDeviceCollectionObj {
        vtbl: &MM_DEVICE_COLLECTION_VTBL,
        refs: AtomicU32::new(1),
    });
    unsafe { *pp_devices = Box::into_raw(obj).cast() };
    S_OK
}

unsafe extern "win64" fn mm_enum_get_default(
    _this: *mut c_void,
    _data_flow: u32,
    _role: u32,
    pp_endpoint: *mut *mut c_void,
) -> i32 {
    if pp_endpoint.is_null() {
        return E_POINTER;
    }
    let obj = Box::new(MmDeviceObj {
        vtbl: &MM_DEVICE_VTBL,
        refs: AtomicU32::new(1),
    });
    unsafe { *pp_endpoint = Box::into_raw(obj).cast() };
    S_OK
}

unsafe extern "win64" fn mm_enum_get_device(
    this: *mut c_void,
    _id: *const u16,
    pp_device: *mut *mut c_void,
) -> i32 {
    unsafe { mm_enum_get_default(this, 0, 0, pp_device) }
}

unsafe extern "win64" fn mm_enum_reg_cb(_this: *mut c_void, _client: *mut c_void) -> i32 {
    S_OK
}

unsafe extern "win64" fn mm_enum_unreg_cb(_this: *mut c_void, _client: *mut c_void) -> i32 {
    S_OK
}

pub unsafe fn create_mm_device_enumerator(riid: *const [u8; 16], ppv: *mut *mut c_void) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    let obj = Box::new(MmDeviceEnumeratorObj {
        vtbl: &MM_DEVICE_ENUMERATOR_VTBL,
        refs: AtomicU32::new(1),
    });
    let raw = Box::into_raw(obj).cast::<c_void>();
    if riid.is_null() {
        unsafe { *ppv = raw };
        return S_OK;
    }
    let hr = unsafe { mm_enum_qi(raw, riid, ppv) };
    unsafe { mm_enum_release(raw) };
    hr
}

#[repr(C)]
struct MmDeviceCollectionVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    get_count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    item: unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32,
}

#[repr(C)]
struct MmDeviceCollectionObj {
    vtbl: *const MmDeviceCollectionVtbl,
    refs: AtomicU32,
}

static MM_DEVICE_COLLECTION_VTBL: MmDeviceCollectionVtbl = MmDeviceCollectionVtbl {
    query_interface: mm_coll_qi,
    add_ref: mm_coll_add_ref,
    release: mm_coll_release,
    get_count: mm_coll_get_count,
    item: mm_coll_item,
};

unsafe extern "win64" fn mm_coll_qi(
    this: *mut c_void,
    _riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    unsafe {
        *ppv = this;
        mm_coll_add_ref(this);
    }
    S_OK
}

unsafe extern "win64" fn mm_coll_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const MmDeviceCollectionObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "win64" fn mm_coll_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const MmDeviceCollectionObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut MmDeviceCollectionObj) });
    }
    prev - 1
}

unsafe extern "win64" fn mm_coll_get_count(_this: *mut c_void, pc_devices: *mut u32) -> i32 {
    if pc_devices.is_null() {
        return E_POINTER;
    }
    unsafe { *pc_devices = 1 };
    S_OK
}

unsafe extern "win64" fn mm_coll_item(
    _this: *mut c_void,
    n_device: u32,
    pp_device: *mut *mut c_void,
) -> i32 {
    if pp_device.is_null() {
        return E_POINTER;
    }
    if n_device != 0 {
        return E_INVALIDARG;
    }
    let obj = Box::new(MmDeviceObj {
        vtbl: &MM_DEVICE_VTBL,
        refs: AtomicU32::new(1),
    });
    unsafe { *pp_device = Box::into_raw(obj).cast() };
    S_OK
}

#[repr(C)]
struct MmDeviceVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    activate: unsafe extern "win64" fn(
        *mut c_void,
        *const [u8; 16],
        u32,
        *mut c_void,
        *mut *mut c_void,
    ) -> i32,
    open_property_store: unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32,
    get_id: unsafe extern "win64" fn(*mut c_void, *mut *mut u16) -> i32,
    get_state: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
}

#[repr(C)]
struct MmDeviceObj {
    vtbl: *const MmDeviceVtbl,
    refs: AtomicU32,
}

static MM_DEVICE_VTBL: MmDeviceVtbl = MmDeviceVtbl {
    query_interface: mm_dev_qi,
    add_ref: mm_dev_add_ref,
    release: mm_dev_release,
    activate: mm_dev_activate,
    open_property_store: mm_dev_open_props,
    get_id: mm_dev_get_id,
    get_state: mm_dev_get_state,
};

unsafe extern "win64" fn mm_dev_qi(
    this: *mut c_void,
    _riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    unsafe {
        *ppv = this;
        mm_dev_add_ref(this);
    }
    S_OK
}

unsafe extern "win64" fn mm_dev_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const MmDeviceObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "win64" fn mm_dev_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const MmDeviceObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut MmDeviceObj) });
    }
    prev - 1
}

fn is_audio_client_iid(id: &[u8; 16]) -> bool {
    *id == IID_IAUDIO_CLIENT || *id == IID_IAUDIO_CLIENT2 || *id == IID_IAUDIO_CLIENT3
}

fn is_spatial_audio_client_iid(id: &[u8; 16]) -> bool {
    *id == IID_ISPATIAL_AUDIO_CLIENT || *id == IID_ISPATIAL_AUDIO_CLIENT2
}

unsafe extern "win64" fn mm_dev_activate(
    _this: *mut c_void,
    riid: *const [u8; 16],
    _clsctx: u32,
    _params: *mut c_void,
    pp_iface: *mut *mut c_void,
) -> i32 {
    if pp_iface.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        tracing::debug!(?id, "IMMDevice::Activate");
        if is_spatial_audio_client_iid(&id) {
            let obj = Box::new(SpatialAudioClientObj {
                vtbl: &SPATIAL_AUDIO_CLIENT_VTBL,
                refs: AtomicU32::new(1),
            });
            unsafe { *pp_iface = Box::into_raw(obj).cast() };
            return S_OK;
        }
        if !is_audio_client_iid(&id) {
            unsafe { *pp_iface = ptr::null_mut() };
            return E_NOINTERFACE;
        }
    } else {
        tracing::debug!("IMMDevice::Activate");
    }
    let state = Arc::new(WasapiState {
        inner: Mutex::new(WasapiInner {
            stream: 0,
            sample_rate: 48_000,
            bytes_per_frame: 8,
            buffer_frames: 960,
            staging: Vec::new(),
        }),
        running: AtomicBool::new(false),
        closed: AtomicBool::new(false),
        pacer_spawned: AtomicBool::new(false),
        event_handle: AtomicIsize::new(0),
        frames_written: AtomicU64::new(0),
    });
    let obj = Box::new(AudioClientObj {
        vtbl: &AUDIO_CLIENT_VTBL,
        refs: AtomicU32::new(1),
        state,
    });
    unsafe { *pp_iface = Box::into_raw(obj).cast() };
    S_OK
}

unsafe extern "win64" fn mm_dev_open_props(
    _this: *mut c_void,
    _stgm: u32,
    pp_props: *mut *mut c_void,
) -> i32 {
    if pp_props.is_null() {
        return E_POINTER;
    }
    let obj = Box::new(PropertyStoreObj {
        vtbl: &PROPERTY_STORE_VTBL,
        refs: AtomicU32::new(1),
    });
    unsafe { *pp_props = Box::into_raw(obj).cast() };
    S_OK
}

unsafe extern "win64" fn mm_dev_get_id(_this: *mut c_void, pp_str: *mut *mut u16) -> i32 {
    if pp_str.is_null() {
        return E_POINTER;
    }
    let id_utf16: Vec<u16> = "{0.0.0.00000000}.{larp-sdl3-audio}\0"
        .encode_utf16()
        .collect();
    let mem = unsafe { libc::malloc(id_utf16.len() * 2) as *mut u16 };
    if mem.is_null() {
        return E_POINTER;
    }
    unsafe {
        ptr::copy_nonoverlapping(id_utf16.as_ptr(), mem, id_utf16.len());
        *pp_str = mem;
    }
    S_OK
}

unsafe extern "win64" fn mm_dev_get_state(_this: *mut c_void, pdw_state: *mut u32) -> i32 {
    if pdw_state.is_null() {
        return E_POINTER;
    }
    unsafe { *pdw_state = 1 };
    S_OK
}

#[repr(C)]
struct PropertyStoreVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    get_count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    get_at: unsafe extern "win64" fn(*mut c_void, u32, *mut c_void) -> i32,
    get_value: unsafe extern "win64" fn(*mut c_void, *const c_void, *mut c_void) -> i32,
    set_value: unsafe extern "win64" fn(*mut c_void, *const c_void, *const c_void) -> i32,
    commit: unsafe extern "win64" fn(*mut c_void) -> i32,
}

#[repr(C)]
struct PropertyStoreObj {
    vtbl: *const PropertyStoreVtbl,
    refs: AtomicU32,
}

static PROPERTY_STORE_VTBL: PropertyStoreVtbl = PropertyStoreVtbl {
    query_interface: prop_qi,
    add_ref: prop_add_ref,
    release: prop_release,
    get_count: prop_get_count,
    get_at: prop_get_at,
    get_value: prop_get_value,
    set_value: prop_set_value,
    commit: prop_commit,
};

unsafe extern "win64" fn prop_qi(
    this: *mut c_void,
    _riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    unsafe {
        *ppv = this;
        prop_add_ref(this);
    }
    S_OK
}

unsafe extern "win64" fn prop_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const PropertyStoreObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "win64" fn prop_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const PropertyStoreObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut PropertyStoreObj) });
    }
    prev - 1
}

unsafe extern "win64" fn prop_get_count(_this: *mut c_void, c_props: *mut u32) -> i32 {
    if !c_props.is_null() {
        unsafe { *c_props = 0 };
    }
    S_OK
}

unsafe extern "win64" fn prop_get_at(_this: *mut c_void, _idx: u32, _pkey: *mut c_void) -> i32 {
    E_INVALIDARG
}

unsafe extern "win64" fn prop_get_value(
    _this: *mut c_void,
    _key: *const c_void,
    pv: *mut c_void,
) -> i32 {
    if !pv.is_null() {
        unsafe { ptr::write_bytes(pv.cast::<u8>(), 0, 24) };
    }
    S_OK
}

unsafe extern "win64" fn prop_set_value(
    _this: *mut c_void,
    _key: *const c_void,
    _pv: *const c_void,
) -> i32 {
    S_OK
}

unsafe extern "win64" fn prop_commit(_this: *mut c_void) -> i32 {
    S_OK
}

struct WasapiInner {
    stream: usize,
    sample_rate: u32,
    bytes_per_frame: usize,
    buffer_frames: u32,
    staging: Vec<u8>,
}

struct WasapiState {
    inner: Mutex<WasapiInner>,
    running: AtomicBool,
    closed: AtomicBool,
    pacer_spawned: AtomicBool,
    event_handle: AtomicIsize,
    frames_written: AtomicU64,
}

impl Drop for WasapiState {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        if let Ok(mut inner) = self.inner.lock() {
            if inner.stream != 0 {
                if let Some(api) = load_sdl_audio() {
                    unsafe { (api.destroy_audio_stream)(inner.stream as *mut c_void) };
                }
                inner.stream = 0;
            }
        }
    }
}

#[repr(C)]
struct AudioClientVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    initialize: unsafe extern "win64" fn(
        *mut c_void,
        u32,
        u32,
        i64,
        i64,
        *const WaveFormatEx,
        *const [u8; 16],
    ) -> i32,
    get_buffer_size: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    get_stream_latency: unsafe extern "win64" fn(*mut c_void, *mut i64) -> i32,
    get_current_padding: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    is_format_supported: unsafe extern "win64" fn(
        *mut c_void,
        u32,
        *const WaveFormatEx,
        *mut *mut WaveFormatEx,
    ) -> i32,
    get_mix_format: unsafe extern "win64" fn(*mut c_void, *mut *mut WaveFormatEx) -> i32,
    get_device_period: unsafe extern "win64" fn(*mut c_void, *mut i64, *mut i64) -> i32,
    start: unsafe extern "win64" fn(*mut c_void) -> i32,
    stop: unsafe extern "win64" fn(*mut c_void) -> i32,
    reset: unsafe extern "win64" fn(*mut c_void) -> i32,
    set_event_handle: unsafe extern "win64" fn(*mut c_void, isize) -> i32,
    get_service: unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    is_offload_capable: unsafe extern "win64" fn(*mut c_void, u32, *mut i32) -> i32,
    set_client_properties: unsafe extern "win64" fn(*mut c_void, *const c_void) -> i32,
    get_buffer_size_limits:
        unsafe extern "win64" fn(*mut c_void, *const WaveFormatEx, i32, *mut i64, *mut i64) -> i32,
    get_shared_mode_engine_period: unsafe extern "win64" fn(
        *mut c_void,
        *const WaveFormatEx,
        *mut u32,
        *mut u32,
        *mut u32,
        *mut u32,
    ) -> i32,
    get_current_shared_mode_engine_period:
        unsafe extern "win64" fn(*mut c_void, *mut *mut WaveFormatEx, *mut u32) -> i32,
    initialize_shared_audio_stream:
        unsafe extern "win64" fn(*mut c_void, u32, u32, *const WaveFormatEx, *const [u8; 16]) -> i32,
}

#[repr(C)]
struct AudioClientObj {
    vtbl: *const AudioClientVtbl,
    refs: AtomicU32,
    state: Arc<WasapiState>,
}

static AUDIO_CLIENT_VTBL: AudioClientVtbl = AudioClientVtbl {
    query_interface: ac_qi,
    add_ref: ac_add_ref,
    release: ac_release,
    initialize: ac_initialize,
    get_buffer_size: ac_get_buffer_size,
    get_stream_latency: ac_get_stream_latency,
    get_current_padding: ac_get_current_padding,
    is_format_supported: ac_is_format_supported,
    get_mix_format: ac_get_mix_format,
    get_device_period: ac_get_device_period,
    start: ac_start,
    stop: ac_stop,
    reset: ac_reset,
    set_event_handle: ac_set_event_handle,
    get_service: ac_get_service,
    is_offload_capable: ac_is_offload_capable,
    set_client_properties: ac_set_client_properties,
    get_buffer_size_limits: ac_get_buffer_size_limits,
    get_shared_mode_engine_period: ac_get_shared_mode_engine_period,
    get_current_shared_mode_engine_period: ac_get_current_shared_mode_engine_period,
    initialize_shared_audio_stream: ac_initialize_shared_audio_stream,
};

unsafe extern "win64" fn ac_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN || is_audio_client_iid(&id) {
            unsafe {
                *ppv = this;
                ac_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

unsafe extern "win64" fn ac_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "win64" fn ac_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut AudioClientObj) });
    }
    prev - 1
}

unsafe extern "win64" fn ac_initialize(
    this: *mut c_void,
    _share_mode: u32,
    _stream_flags: u32,
    hns_buffer_duration: i64,
    _hns_periodicity: i64,
    p_format: *const WaveFormatEx,
    _session_guid: *const [u8; 16],
) -> i32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let (sample_rate, channels, bits, is_float) = if p_format.is_null() {
        (48_000u32, 2u16, 32u16, true)
    } else {
        let fmt = unsafe { ptr::read_unaligned(p_format) };
        let float =
            fmt.w_format_tag == 3 || (fmt.w_format_tag == 0xFFFE && fmt.w_bits_per_sample == 32);
        (
            fmt.n_samples_per_sec.max(8000),
            fmt.n_channels.max(1),
            fmt.w_bits_per_sample.max(16),
            float,
        )
    };
    let bytes_per_frame = (channels as usize) * ((bits as usize) / 8).max(2);
    let dur_100ns = hns_buffer_duration.max(200_000) as u64;
    let buffer_frames = ((sample_rate as u64 * dur_100ns) / 10_000_000).max(480) as u32;
    tracing::debug!(share_mode = _share_mode, stream_flags = _stream_flags, hns_buffer_duration, sample_rate, channels, buffer_frames, "IAudioClient::Initialize");
    let stream = open_sdl_stream(sample_rate, channels, is_float) as usize;
    if let Ok(mut inner) = obj.state.inner.lock() {
        inner.stream = stream;
        inner.sample_rate = sample_rate;
        inner.bytes_per_frame = bytes_per_frame;
        inner.buffer_frames = buffer_frames;
        inner
            .staging
            .resize(buffer_frames as usize * bytes_per_frame, 0);
    }
    S_OK
}

unsafe extern "win64" fn ac_get_buffer_size(this: *mut c_void, p_frames: *mut u32) -> i32 {
    if p_frames.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let frames = obj
        .state
        .inner
        .lock()
        .map(|i| i.buffer_frames)
        .unwrap_or(960);
    unsafe { *p_frames = frames };
    S_OK
}

unsafe extern "win64" fn ac_get_stream_latency(_this: *mut c_void, phns: *mut i64) -> i32 {
    if phns.is_null() {
        return E_POINTER;
    }
    unsafe { *phns = 100_000 };
    S_OK
}

fn wasapi_queued_frames(inner: &WasapiInner) -> u32 {
    if inner.stream == 0 || inner.bytes_per_frame == 0 {
        return 0;
    }
    let Some(api) = load_sdl_audio() else {
        return 0;
    };
    let queued_bytes = unsafe { (api.get_audio_stream_queued)(inner.stream as *mut c_void) };
    if queued_bytes <= 0 {
        return 0;
    }
    ((queued_bytes as usize) / inner.bytes_per_frame).min(inner.buffer_frames as usize) as u32
}

unsafe extern "win64" fn ac_get_current_padding(this: *mut c_void, p_padding: *mut u32) -> i32 {
    if p_padding.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let padding = obj
        .state
        .inner
        .lock()
        .map(|inner| wasapi_queued_frames(&inner))
        .unwrap_or(0);
    unsafe { *p_padding = padding };
    S_OK
}

unsafe extern "win64" fn ac_is_format_supported(
    _this: *mut c_void,
    _share_mode: u32,
    p_format: *const WaveFormatEx,
    pp_closest: *mut *mut WaveFormatEx,
) -> i32 {
    if p_format.is_null() {
        return E_POINTER;
    }
    if !pp_closest.is_null() {
        unsafe { *pp_closest = ptr::null_mut() };
    }
    S_OK
}

unsafe extern "win64" fn ac_get_mix_format(
    _this: *mut c_void,
    pp_format: *mut *mut WaveFormatEx,
) -> i32 {
    if pp_format.is_null() {
        return E_POINTER;
    }
    let mem = unsafe { libc::malloc(std::mem::size_of::<WaveFormatExtensible>()) };
    if mem.is_null() {
        return E_POINTER;
    }
    let fmt = WaveFormatExtensible {
        format: WaveFormatEx {
            w_format_tag: 0xFFFE,
            n_channels: 2,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 48_000 * 8,
            n_block_align: 8,
            w_bits_per_sample: 32,
            cb_size: 22,
        },
        valid_bits_per_sample: 32,
        dw_channel_mask: 0x3,
        sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
    };
    unsafe {
        ptr::write_unaligned(mem as *mut WaveFormatExtensible, fmt);
        *pp_format = mem.cast();
    }
    S_OK
}

unsafe extern "win64" fn ac_get_device_period(
    _this: *mut c_void,
    p_default: *mut i64,
    p_min: *mut i64,
) -> i32 {
    if !p_default.is_null() {
        unsafe { *p_default = 100_000 };
    }
    if !p_min.is_null() {
        unsafe { *p_min = 30_000 };
    }
    S_OK
}

unsafe extern "win64" fn ac_start(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let event_handle = obj.state.event_handle.load(Ordering::Acquire);
    tracing::debug!(event_handle, "IAudioClient::Start");
    obj.state.running.store(true, Ordering::Release);
    if let Ok(inner) = obj.state.inner.lock() {
        if inner.stream != 0 {
            if let Some(api) = load_sdl_audio() {
                let _ = unsafe { (api.resume_audio_stream_device)(inner.stream as *mut c_void) };
            }
        }
    }
    if event_handle != 0 {
        spawn_wasapi_event_pacer(Arc::clone(&obj.state));
    }
    S_OK
}

unsafe extern "win64" fn ac_stop(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    obj.state.running.store(false, Ordering::Release);
    if let Ok(inner) = obj.state.inner.lock() {
        if inner.stream != 0 {
            if let Some(api) = load_sdl_audio() {
                let _ = unsafe { (api.pause_audio_stream_device)(inner.stream as *mut c_void) };
            }
        }
    }
    S_OK
}

unsafe extern "win64" fn ac_reset(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    obj.state.frames_written.store(0, Ordering::Release);
    if let Ok(inner) = obj.state.inner.lock() {
        if inner.stream != 0 {
            if let Some(api) = load_sdl_audio() {
                let _ = unsafe { (api.clear_audio_stream)(inner.stream as *mut c_void) };
            }
        }
    }
    S_OK
}

unsafe extern "win64" fn ac_set_event_handle(this: *mut c_void, handle: isize) -> i32 {
    tracing::debug!(handle, "IAudioClient::SetEventHandle");
    let obj = unsafe { &*(this as *const AudioClientObj) };
    obj.state.event_handle.store(handle, Ordering::Release);
    if handle != 0 && obj.state.running.load(Ordering::Acquire) {
        spawn_wasapi_event_pacer(Arc::clone(&obj.state));
    }
    S_OK
}

fn spawn_wasapi_event_pacer(state: Arc<WasapiState>) {
    if state.pacer_spawned.swap(true, Ordering::AcqRel) {
        return;
    }
    let weak: Weak<WasapiState> = Arc::downgrade(&state);
    if std::thread::Builder::new()
        .name("wasapi-pacer".to_owned())
        .spawn(move || {
            loop {
                let Some(st) = weak.upgrade() else {
                    break;
                };
                if st.closed.load(Ordering::Acquire) {
                    break;
                }
                if st.running.load(Ordering::Acquire) {
                    let has_space = st
                        .inner
                        .lock()
                        .map(|inner| wasapi_queued_frames(&inner) < inner.buffer_frames)
                        .unwrap_or(true);
                    if has_space {
                        let h = st.event_handle.load(Ordering::Acquire);
                        if h != 0 {
                            signal_win32_event(h);
                        }
                    }
                }
                drop(st);
                std::thread::sleep(Duration::from_millis(10));
            }
        })
        .is_err()
    {
        state.pacer_spawned.store(false, Ordering::Release);
    }
}

unsafe extern "win64" fn ac_is_offload_capable(
    _this: *mut c_void,
    _category: u32,
    pb_offload: *mut i32,
) -> i32 {
    if !pb_offload.is_null() {
        unsafe { *pb_offload = 0 };
    }
    S_OK
}

unsafe extern "win64" fn ac_set_client_properties(
    _this: *mut c_void,
    _props: *const c_void,
) -> i32 {
    S_OK
}

unsafe extern "win64" fn ac_get_buffer_size_limits(
    _this: *mut c_void,
    _p_format: *const WaveFormatEx,
    _event_driven: i32,
    phns_min: *mut i64,
    phns_max: *mut i64,
) -> i32 {
    if !phns_min.is_null() {
        unsafe { *phns_min = 30_000 };
    }
    if !phns_max.is_null() {
        unsafe { *phns_max = 1_000_000 };
    }
    S_OK
}

unsafe extern "win64" fn ac_get_shared_mode_engine_period(
    _this: *mut c_void,
    _p_format: *const WaveFormatEx,
    p_default: *mut u32,
    p_fundamental: *mut u32,
    p_min: *mut u32,
    p_max: *mut u32,
) -> i32 {
    if !p_default.is_null() {
        unsafe { *p_default = 480 };
    }
    if !p_fundamental.is_null() {
        unsafe { *p_fundamental = 480 };
    }
    if !p_min.is_null() {
        unsafe { *p_min = 480 };
    }
    if !p_max.is_null() {
        unsafe { *p_max = 480 };
    }
    S_OK
}

unsafe extern "win64" fn ac_get_current_shared_mode_engine_period(
    this: *mut c_void,
    pp_format: *mut *mut WaveFormatEx,
    p_current: *mut u32,
) -> i32 {
    if !pp_format.is_null() {
        let hr = unsafe { ac_get_mix_format(this, pp_format) };
        if hr != S_OK {
            return hr;
        }
    }
    if !p_current.is_null() {
        unsafe { *p_current = 480 };
    }
    S_OK
}

unsafe extern "win64" fn ac_initialize_shared_audio_stream(
    this: *mut c_void,
    stream_flags: u32,
    period_in_frames: u32,
    p_format: *const WaveFormatEx,
    session_guid: *const [u8; 16],
) -> i32 {
    let dur = (period_in_frames.max(480) as i64) * 10_000_000 / 48_000;
    unsafe { ac_initialize(this, 0, stream_flags, dur, 0, p_format, session_guid) }
}

unsafe extern "win64" fn ac_get_service(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if riid.is_null() {
        unsafe { *ppv = ptr::null_mut() };
        return E_NOINTERFACE;
    }
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let id = unsafe { *riid };
    if id == IID_IAUDIO_RENDER_CLIENT {
        let rc = Box::new(AudioRenderClientObj {
            vtbl: &AUDIO_RENDER_CLIENT_VTBL,
            refs: AtomicU32::new(1),
            state: Arc::clone(&obj.state),
        });
        unsafe { *ppv = Box::into_raw(rc).cast() };
        S_OK
    } else if id == IID_IAUDIO_CLOCK {
        let clk = Box::new(AudioClockObj {
            vtbl: &AUDIO_CLOCK_VTBL,
            refs: AtomicU32::new(1),
            state: Arc::clone(&obj.state),
        });
        unsafe { *ppv = Box::into_raw(clk).cast() };
        S_OK
    } else {
        unsafe { *ppv = ptr::null_mut() };
        E_NOINTERFACE
    }
}

#[repr(C)]
struct AudioRenderClientVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    get_buffer: unsafe extern "win64" fn(*mut c_void, u32, *mut *mut u8) -> i32,
    release_buffer: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
}

#[repr(C)]
struct AudioRenderClientObj {
    vtbl: *const AudioRenderClientVtbl,
    refs: AtomicU32,
    state: Arc<WasapiState>,
}

static AUDIO_RENDER_CLIENT_VTBL: AudioRenderClientVtbl = AudioRenderClientVtbl {
    query_interface: arc_qi,
    add_ref: arc_add_ref,
    release: arc_release,
    get_buffer: arc_get_buffer,
    release_buffer: arc_release_buffer,
};

unsafe extern "win64" fn arc_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN || id == IID_IAUDIO_RENDER_CLIENT {
            unsafe {
                *ppv = this;
                arc_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

unsafe extern "win64" fn arc_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioRenderClientObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "win64" fn arc_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioRenderClientObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut AudioRenderClientObj) });
    }
    prev - 1
}

unsafe extern "win64" fn arc_get_buffer(
    this: *mut c_void,
    num_frames: u32,
    pp_data: *mut *mut u8,
) -> i32 {
    if pp_data.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const AudioRenderClientObj) };
    let Ok(mut inner) = obj.state.inner.lock() else {
        return E_POINTER;
    };
    let need = (num_frames as usize) * inner.bytes_per_frame.max(4);
    if inner.staging.len() < need {
        inner.staging.resize(need, 0);
    }
    unsafe { *pp_data = inner.staging.as_mut_ptr() };
    S_OK
}

unsafe extern "win64" fn arc_release_buffer(this: *mut c_void, num_frames: u32, flags: u32) -> i32 {
    let obj = unsafe { &*(this as *const AudioRenderClientObj) };
    obj.state
        .frames_written
        .fetch_add(num_frames as u64, Ordering::Relaxed);
    if num_frames == 0 {
        return S_OK;
    }
    let Ok(mut inner) = obj.state.inner.lock() else {
        return S_OK;
    };
    let byte_len = (num_frames as usize) * inner.bytes_per_frame;
    if (flags & 0x2) != 0 && byte_len <= inner.staging.len() {
        inner.staging[..byte_len].fill(0);
    }
    if inner.stream != 0 && byte_len <= inner.staging.len() {
        if let Some(api) = load_sdl_audio() {
            let max_bytes = (inner.buffer_frames as usize)
                .saturating_mul(inner.bytes_per_frame)
                .saturating_mul(2);
            let queued =
                unsafe { (api.get_audio_stream_queued)(inner.stream as *mut c_void) }.max(0)
                    as usize;
            if max_bytes == 0 || queued < max_bytes {
                let _ = unsafe {
                    (api.put_audio_stream_data)(
                        inner.stream as *mut c_void,
                        inner.staging.as_ptr().cast(),
                        byte_len as c_int,
                    )
                };
            }
        }
    }
    S_OK
}

#[repr(C)]
struct AudioClockVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    get_frequency: unsafe extern "win64" fn(*mut c_void, *mut u64) -> i32,
    get_position: unsafe extern "win64" fn(*mut c_void, *mut u64, *mut u64) -> i32,
    get_characteristics: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
}

#[repr(C)]
struct AudioClockObj {
    vtbl: *const AudioClockVtbl,
    refs: AtomicU32,
    state: Arc<WasapiState>,
}

static AUDIO_CLOCK_VTBL: AudioClockVtbl = AudioClockVtbl {
    query_interface: clk_qi,
    add_ref: clk_add_ref,
    release: clk_release,
    get_frequency: clk_get_frequency,
    get_position: clk_get_position,
    get_characteristics: clk_get_characteristics,
};

unsafe extern "win64" fn clk_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN || id == IID_IAUDIO_CLOCK {
            unsafe {
                *ppv = this;
                clk_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

unsafe extern "win64" fn clk_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioClockObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "win64" fn clk_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioClockObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut AudioClockObj) });
    }
    prev - 1
}

unsafe extern "win64" fn clk_get_frequency(this: *mut c_void, p_freq: *mut u64) -> i32 {
    if p_freq.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const AudioClockObj) };
    let rate = obj
        .state
        .inner
        .lock()
        .map(|i| i.sample_rate as u64)
        .unwrap_or(48_000);
    unsafe { *p_freq = rate };
    S_OK
}

unsafe extern "win64" fn clk_get_position(
    this: *mut c_void,
    p_pos: *mut u64,
    p_qpc: *mut u64,
) -> i32 {
    if p_pos.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const AudioClockObj) };
    unsafe { *p_pos = obj.state.frames_written.load(Ordering::Relaxed) };
    if !p_qpc.is_null() {
        unsafe { *p_qpc = mf_get_system_time() as u64 };
    }
    S_OK
}

unsafe extern "win64" fn clk_get_characteristics(_this: *mut c_void, p_chars: *mut u32) -> i32 {
    if !p_chars.is_null() {
        unsafe { *p_chars = 1 };
    }
    S_OK
}

const AUDIO_OBJECT_TYPE_DYNAMIC: u32 = 1 << 0;
const AUDIO_OBJECT_TYPE_FRONT_LEFT: u32 = 1 << 1;
const AUDIO_OBJECT_TYPE_FRONT_RIGHT: u32 = 1 << 2;
const AUDIO_OBJECT_TYPE_FRONT_CENTER: u32 = 1 << 3;
const AUDIO_OBJECT_TYPE_LOW_FREQUENCY: u32 = 1 << 4;
const AUDIO_OBJECT_TYPE_SIDE_LEFT: u32 = 1 << 5;
const AUDIO_OBJECT_TYPE_SIDE_RIGHT: u32 = 1 << 6;
const AUDIO_OBJECT_TYPE_BACK_LEFT: u32 = 1 << 7;
const AUDIO_OBJECT_TYPE_BACK_RIGHT: u32 = 1 << 8;
const AUDIO_OBJECT_TYPE_TOP_FRONT_LEFT: u32 = 1 << 9;
const AUDIO_OBJECT_TYPE_TOP_FRONT_RIGHT: u32 = 1 << 10;
const AUDIO_OBJECT_TYPE_TOP_BACK_LEFT: u32 = 1 << 11;
const AUDIO_OBJECT_TYPE_TOP_BACK_RIGHT: u32 = 1 << 12;
const AUDIO_OBJECT_TYPE_BACK_CENTER: u32 = 1 << 17;
const VT_BLOB: u16 = 65;

#[repr(C)]
struct PropVariantBlob {
    vt: u16,
    reserved: [u16; 3],
    cb_size: u32,
    _pad: u32,
    p_data: *const u8,
}

#[repr(C)]
struct SpatialAudioObjectRenderStreamActivationParams {
    object_format: *const WaveFormatEx,
    static_object_type_mask: u32,
    min_dynamic_object_count: u32,
    max_dynamic_object_count: u32,
    category: u32,
    event_handle: isize,
    notify_object: *mut c_void,
}

#[repr(C)]
struct AudioFormatEnumeratorVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    get_count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    get_format: unsafe extern "win64" fn(*mut c_void, u32, *mut *mut WaveFormatEx) -> i32,
}

#[repr(C)]
struct AudioFormatEnumeratorObj {
    vtbl: *const AudioFormatEnumeratorVtbl,
    refs: AtomicU32,
    format: WaveFormatEx,
}

static AUDIO_FORMAT_ENUMERATOR_VTBL: AudioFormatEnumeratorVtbl = AudioFormatEnumeratorVtbl {
    query_interface: afe_qi,
    add_ref: afe_add_ref,
    release: afe_release,
    get_count: afe_get_count,
    get_format: afe_get_format,
};

unsafe extern "win64" fn afe_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN || id == IID_IAUDIO_FORMAT_ENUMERATOR {
            unsafe {
                *ppv = this;
                afe_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

unsafe extern "win64" fn afe_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioFormatEnumeratorObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "win64" fn afe_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioFormatEnumeratorObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut AudioFormatEnumeratorObj) });
    }
    prev - 1
}

unsafe extern "win64" fn afe_get_count(_this: *mut c_void, count: *mut u32) -> i32 {
    if count.is_null() {
        return E_POINTER;
    }
    unsafe { *count = 1 };
    S_OK
}

unsafe extern "win64" fn afe_get_format(
    this: *mut c_void,
    index: u32,
    pp_format: *mut *mut WaveFormatEx,
) -> i32 {
    if pp_format.is_null() {
        return E_POINTER;
    }
    if index != 0 {
        unsafe { *pp_format = ptr::null_mut() };
        return E_INVALIDARG;
    }
    let obj = this as *mut AudioFormatEnumeratorObj;
    unsafe { *pp_format = ptr::addr_of_mut!((*obj).format) };
    S_OK
}

#[repr(C)]
struct SpatialAudioClientVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    get_static_object_position:
        unsafe extern "win64" fn(*mut c_void, u32, *mut f32, *mut f32, *mut f32) -> i32,
    get_native_static_object_type_mask: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    get_max_dynamic_object_count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    get_supported_audio_object_format_enumerator:
        unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32,
    get_max_frame_count: unsafe extern "win64" fn(*mut c_void, *const WaveFormatEx, *mut u32) -> i32,
    is_audio_object_format_supported: unsafe extern "win64" fn(*mut c_void, *const WaveFormatEx) -> i32,
    is_spatial_audio_stream_available:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *const c_void) -> i32,
    activate_spatial_audio_stream: unsafe extern "win64" fn(
        *mut c_void,
        *const c_void,
        *const [u8; 16],
        *mut *mut c_void,
    ) -> i32,
    is_offload_capable: unsafe extern "win64" fn(*mut c_void, u32, *mut i32) -> i32,
    get_max_frame_count_for_category:
        unsafe extern "win64" fn(*mut c_void, u32, i32, *const WaveFormatEx, *mut u32) -> i32,
}

#[repr(C)]
struct SpatialAudioClientObj {
    vtbl: *const SpatialAudioClientVtbl,
    refs: AtomicU32,
}

static SPATIAL_AUDIO_CLIENT_VTBL: SpatialAudioClientVtbl = SpatialAudioClientVtbl {
    query_interface: sac_qi,
    add_ref: sac_add_ref,
    release: sac_release,
    get_static_object_position: sac_get_static_object_position,
    get_native_static_object_type_mask: sac_get_native_static_object_type_mask,
    get_max_dynamic_object_count: sac_get_max_dynamic_object_count,
    get_supported_audio_object_format_enumerator: sac_get_supported_format_enumerator,
    get_max_frame_count: sac_get_max_frame_count,
    is_audio_object_format_supported: sac_is_audio_object_format_supported,
    is_spatial_audio_stream_available: sac_is_spatial_audio_stream_available,
    activate_spatial_audio_stream: sac_activate_spatial_audio_stream,
    is_offload_capable: sac_is_offload_capable,
    get_max_frame_count_for_category: sac_get_max_frame_count_for_category,
};

unsafe extern "win64" fn sac_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN || is_spatial_audio_client_iid(&id) {
            unsafe {
                *ppv = this;
                sac_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

unsafe extern "win64" fn sac_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const SpatialAudioClientObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "win64" fn sac_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const SpatialAudioClientObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut SpatialAudioClientObj) });
    }
    prev - 1
}

unsafe extern "win64" fn sac_get_static_object_position(
    _this: *mut c_void,
    obj_type: u32,
    x: *mut f32,
    y: *mut f32,
    z: *mut f32,
) -> i32 {
    if x.is_null() || y.is_null() || z.is_null() {
        return E_POINTER;
    }
    let (px, py, pz) = match obj_type {
        AUDIO_OBJECT_TYPE_FRONT_LEFT => (-0.5, 0.0, -0.866_025_4),
        AUDIO_OBJECT_TYPE_FRONT_RIGHT => (0.5, 0.0, -0.866_025_4),
        AUDIO_OBJECT_TYPE_FRONT_CENTER | AUDIO_OBJECT_TYPE_LOW_FREQUENCY => (0.0, 0.0, -1.0),
        AUDIO_OBJECT_TYPE_SIDE_LEFT => (-1.0, 0.0, 0.0),
        AUDIO_OBJECT_TYPE_SIDE_RIGHT => (1.0, 0.0, 0.0),
        AUDIO_OBJECT_TYPE_BACK_LEFT => (-0.707_106_77, 0.0, 0.707_106_77),
        AUDIO_OBJECT_TYPE_BACK_RIGHT => (0.707_106_77, 0.0, 0.707_106_77),
        AUDIO_OBJECT_TYPE_TOP_FRONT_LEFT => (-0.5, 0.707_106_77, -0.5),
        AUDIO_OBJECT_TYPE_TOP_FRONT_RIGHT => (0.5, 0.707_106_77, -0.5),
        AUDIO_OBJECT_TYPE_TOP_BACK_LEFT => (-0.5, 0.707_106_77, 0.5),
        AUDIO_OBJECT_TYPE_TOP_BACK_RIGHT => (0.5, 0.707_106_77, 0.5),
        AUDIO_OBJECT_TYPE_BACK_CENTER => (0.0, 0.0, 1.0),
        _ => (0.0, 0.0, -1.0),
    };
    unsafe {
        *x = px;
        *y = py;
        *z = pz;
    }
    S_OK
}

unsafe extern "win64" fn sac_get_native_static_object_type_mask(
    _this: *mut c_void,
    mask: *mut u32,
) -> i32 {
    if mask.is_null() {
        return E_POINTER;
    }
    unsafe { *mask = AUDIO_OBJECT_TYPE_FRONT_LEFT | AUDIO_OBJECT_TYPE_FRONT_RIGHT };
    S_OK
}

unsafe extern "win64" fn sac_get_max_dynamic_object_count(
    _this: *mut c_void,
    value: *mut u32,
) -> i32 {
    if value.is_null() {
        return E_POINTER;
    }
    unsafe { *value = 128 };
    S_OK
}

unsafe extern "win64" fn sac_get_supported_format_enumerator(
    _this: *mut c_void,
    enumerator: *mut *mut c_void,
) -> i32 {
    if enumerator.is_null() {
        return E_POINTER;
    }
    let obj = Box::new(AudioFormatEnumeratorObj {
        vtbl: &AUDIO_FORMAT_ENUMERATOR_VTBL,
        refs: AtomicU32::new(1),
        format: WaveFormatEx {
            w_format_tag: 3,
            n_channels: 1,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 192_000,
            n_block_align: 4,
            w_bits_per_sample: 32,
            cb_size: 0,
        },
    });
    unsafe { *enumerator = Box::into_raw(obj).cast() };
    S_OK
}

fn spatial_frame_count_for_format(format: *const WaveFormatEx) -> (u32, u32) {
    let sample_rate = if format.is_null() {
        48_000
    } else {
        let fmt = unsafe { ptr::read_unaligned(format) };
        fmt.n_samples_per_sec.max(8_000)
    };
    let frame_count = (sample_rate / 100).max(256);
    (sample_rate, frame_count)
}

unsafe extern "win64" fn sac_get_max_frame_count(
    _this: *mut c_void,
    format: *const WaveFormatEx,
    frame_count: *mut u32,
) -> i32 {
    if frame_count.is_null() {
        return E_POINTER;
    }
    let (_, frames) = spatial_frame_count_for_format(format);
    unsafe { *frame_count = frames };
    S_OK
}

unsafe extern "win64" fn sac_is_audio_object_format_supported(
    _this: *mut c_void,
    format: *const WaveFormatEx,
) -> i32 {
    if format.is_null() {
        return E_POINTER;
    }
    S_OK
}

unsafe extern "win64" fn sac_is_spatial_audio_stream_available(
    _this: *mut c_void,
    _stream_uuid: *const [u8; 16],
    _auxiliary_info: *const c_void,
) -> i32 {
    S_OK
}

unsafe extern "win64" fn sac_is_offload_capable(
    _this: *mut c_void,
    _category: u32,
    is_offload_capable: *mut i32,
) -> i32 {
    if is_offload_capable.is_null() {
        return E_POINTER;
    }
    unsafe { *is_offload_capable = 0 };
    S_OK
}

unsafe extern "win64" fn sac_get_max_frame_count_for_category(
    this: *mut c_void,
    _category: u32,
    _offload_enabled: i32,
    format: *const WaveFormatEx,
    frame_count: *mut u32,
) -> i32 {
    unsafe { sac_get_max_frame_count(this, format, frame_count) }
}

fn is_spatial_stream_iid(id: &[u8; 16]) -> bool {
    *id == IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM
        || *id == IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE
}

struct SpatialObjData {
    obj_type: u32,
    active: bool,
    end_of_stream: bool,
    eos_frames: Option<u32>,
    written: bool,
    volume: f32,
    position: [f32; 3],
    samples: Vec<f32>,
}

struct SpatialAudioStreamInner {
    stream: usize,
    frame_count: u32,
    max_dynamic: u32,
    mix_buf: Vec<f32>,
    objects: Vec<Arc<Mutex<SpatialObjData>>>,
}

struct SpatialAudioStreamState {
    inner: Mutex<SpatialAudioStreamInner>,
    clock_state: Arc<WasapiState>,
    running: AtomicBool,
    closed: AtomicBool,
    pacer_spawned: AtomicBool,
    event_handle: AtomicIsize,
    period_ms: u64,
}

impl Drop for SpatialAudioStreamState {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        self.running.store(false, Ordering::Release);
        if let Ok(mut inner) = self.inner.lock() {
            inner.objects.clear();
            if inner.stream != 0 {
                if let Some(api) = load_sdl_audio() {
                    unsafe { (api.destroy_audio_stream)(inner.stream as *mut c_void) };
                }
                inner.stream = 0;
            }
        }
    }
}

unsafe extern "win64" fn sac_activate_spatial_audio_stream(
    _this: *mut c_void,
    activation_params: *const c_void,
    riid: *const [u8; 16],
    stream_out: *mut *mut c_void,
) -> i32 {
    if stream_out.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id != IID_IUNKNOWN && !is_spatial_stream_iid(&id) {
            unsafe { *stream_out = ptr::null_mut() };
            return E_NOINTERFACE;
        }
    }
    let mut sample_rate = 48_000u32;
    let mut frame_count = 480u32;
    let mut static_mask = AUDIO_OBJECT_TYPE_FRONT_LEFT | AUDIO_OBJECT_TYPE_FRONT_RIGHT;
    let mut max_dynamic = 128u32;
    let mut event_handle = 0isize;
    if !activation_params.is_null() {
        let pv = unsafe { &*(activation_params as *const PropVariantBlob) };
        if pv.vt == VT_BLOB
            && !pv.p_data.is_null()
            && (pv.cb_size as usize)
                >= std::mem::size_of::<SpatialAudioObjectRenderStreamActivationParams>()
        {
            let params = unsafe {
                ptr::read_unaligned(
                    pv.p_data as *const SpatialAudioObjectRenderStreamActivationParams,
                )
            };
            let (rate, frames) = spatial_frame_count_for_format(params.object_format);
            sample_rate = rate;
            frame_count = frames;
            static_mask = params.static_object_type_mask;
            max_dynamic = params.max_dynamic_object_count;
            event_handle = params.event_handle;
        }
    }
    tracing::debug!(
        sample_rate,
        static_mask,
        max_dynamic,
        event_handle,
        frame_count,
        "ISpatialAudioClient::ActivateSpatialAudioStream"
    );
    let sdl_stream = open_sdl_stream(sample_rate, 2, true) as usize;
    let period_ms = ((frame_count as u64 * 1000) / (sample_rate.max(1) as u64)).clamp(1, 50);
    let clock_state = Arc::new(WasapiState {
        inner: Mutex::new(WasapiInner {
            stream: 0,
            sample_rate,
            bytes_per_frame: 8,
            buffer_frames: frame_count,
            staging: Vec::new(),
        }),
        running: AtomicBool::new(false),
        closed: AtomicBool::new(false),
        pacer_spawned: AtomicBool::new(false),
        event_handle: AtomicIsize::new(0),
        frames_written: AtomicU64::new(0),
    });
    let state = Arc::new(SpatialAudioStreamState {
        inner: Mutex::new(SpatialAudioStreamInner {
            stream: sdl_stream,
            frame_count,
            max_dynamic,
            mix_buf: vec![0.0f32; frame_count as usize * 2],
            objects: Vec::new(),
        }),
        clock_state,
        running: AtomicBool::new(false),
        closed: AtomicBool::new(false),
        pacer_spawned: AtomicBool::new(false),
        event_handle: AtomicIsize::new(event_handle),
        period_ms,
    });
    let obj = Box::new(SpatialAudioStreamObj {
        vtbl: &SPATIAL_AUDIO_STREAM_VTBL,
        refs: AtomicU32::new(1),
        state,
    });
    unsafe { *stream_out = Box::into_raw(obj).cast() };
    S_OK
}

#[repr(C)]
struct SpatialAudioStreamVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    get_available_dynamic_object_count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    get_service: unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    start: unsafe extern "win64" fn(*mut c_void) -> i32,
    stop: unsafe extern "win64" fn(*mut c_void) -> i32,
    reset: unsafe extern "win64" fn(*mut c_void) -> i32,
    begin_updating_audio_objects:
        unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32,
    end_updating_audio_objects: unsafe extern "win64" fn(*mut c_void) -> i32,
    activate_spatial_audio_object:
        unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32,
}

#[repr(C)]
struct SpatialAudioStreamObj {
    vtbl: *const SpatialAudioStreamVtbl,
    refs: AtomicU32,
    state: Arc<SpatialAudioStreamState>,
}

static SPATIAL_AUDIO_STREAM_VTBL: SpatialAudioStreamVtbl = SpatialAudioStreamVtbl {
    query_interface: sas_qi,
    add_ref: sas_add_ref,
    release: sas_release,
    get_available_dynamic_object_count: sas_get_available_dynamic_object_count,
    get_service: sas_get_service,
    start: sas_start,
    stop: sas_stop,
    reset: sas_reset,
    begin_updating_audio_objects: sas_begin_updating_audio_objects,
    end_updating_audio_objects: sas_end_updating_audio_objects,
    activate_spatial_audio_object: sas_activate_spatial_audio_object,
};

unsafe extern "win64" fn sas_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN || is_spatial_stream_iid(&id) {
            unsafe {
                *ppv = this;
                sas_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

unsafe extern "win64" fn sas_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "win64" fn sas_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut SpatialAudioStreamObj) });
    }
    prev - 1
}

fn spatial_available_dynamic(inner: &SpatialAudioStreamInner) -> u32 {
    let active_dynamic = inner
        .objects
        .iter()
        .filter(|o| {
            o.lock()
                .map(|d| d.obj_type == AUDIO_OBJECT_TYPE_DYNAMIC && d.active)
                .unwrap_or(false)
        })
        .count() as u32;
    inner.max_dynamic.saturating_sub(active_dynamic)
}

unsafe extern "win64" fn sas_get_available_dynamic_object_count(
    this: *mut c_void,
    value: *mut u32,
) -> i32 {
    if value.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let avail = obj
        .state
        .inner
        .lock()
        .map(|i| spatial_available_dynamic(&i))
        .unwrap_or(0);
    unsafe { *value = avail };
    S_OK
}

unsafe extern "win64" fn sas_get_service(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if riid.is_null() {
        unsafe { *ppv = ptr::null_mut() };
        return E_NOINTERFACE;
    }
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let id = unsafe { *riid };
    if id == IID_IAUDIO_CLOCK {
        let clk = Box::new(AudioClockObj {
            vtbl: &AUDIO_CLOCK_VTBL,
            refs: AtomicU32::new(1),
            state: Arc::clone(&obj.state.clock_state),
        });
        unsafe { *ppv = Box::into_raw(clk).cast() };
        S_OK
    } else {
        unsafe { *ppv = ptr::null_mut() };
        E_NOINTERFACE
    }
}

fn spawn_spatial_audio_pacer(state: Arc<SpatialAudioStreamState>) {
    if state.pacer_spawned.swap(true, Ordering::AcqRel) {
        return;
    }
    let period = Duration::from_millis(state.period_ms);
    let weak: Weak<SpatialAudioStreamState> = Arc::downgrade(&state);
    if std::thread::Builder::new()
        .name("spatial-audio-pacer".to_owned())
        .spawn(move || {
            loop {
                let Some(st) = weak.upgrade() else {
                    break;
                };
                if st.closed.load(Ordering::Acquire) {
                    break;
                }
                if st.running.load(Ordering::Acquire) {
                    let h = st.event_handle.load(Ordering::Acquire);
                    if h != 0 {
                        signal_win32_event(h);
                    }
                }
                drop(st);
                std::thread::sleep(period);
            }
        })
        .is_err()
    {
        state.pacer_spawned.store(false, Ordering::Release);
    }
}

unsafe extern "win64" fn sas_start(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let event_handle = obj.state.event_handle.load(Ordering::Acquire);
    tracing::debug!(event_handle, "ISpatialAudioObjectRenderStream::Start");
    obj.state.running.store(true, Ordering::Release);
    if let Ok(inner) = obj.state.inner.lock() {
        if inner.stream != 0 {
            if let Some(api) = load_sdl_audio() {
                let _ = unsafe { (api.resume_audio_stream_device)(inner.stream as *mut c_void) };
            }
        }
    }
    if event_handle != 0 {
        spawn_spatial_audio_pacer(Arc::clone(&obj.state));
    }
    S_OK
}

unsafe extern "win64" fn sas_stop(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    obj.state.running.store(false, Ordering::Release);
    if let Ok(inner) = obj.state.inner.lock() {
        if inner.stream != 0 {
            if let Some(api) = load_sdl_audio() {
                let _ = unsafe { (api.pause_audio_stream_device)(inner.stream as *mut c_void) };
            }
        }
    }
    S_OK
}

unsafe extern "win64" fn sas_reset(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    obj.state
        .clock_state
        .frames_written
        .store(0, Ordering::Release);
    if let Ok(mut inner) = obj.state.inner.lock() {
        inner.objects.clear();
        inner.mix_buf.fill(0.0);
        if inner.stream != 0 {
            if let Some(api) = load_sdl_audio() {
                let _ = unsafe { (api.clear_audio_stream)(inner.stream as *mut c_void) };
            }
        }
    }
    S_OK
}

unsafe extern "win64" fn sas_begin_updating_audio_objects(
    this: *mut c_void,
    available_dynamic: *mut u32,
    frame_count_per_buffer: *mut u32,
) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let Ok(mut inner) = obj.state.inner.lock() else {
        return E_POINTER;
    };
    let avail = spatial_available_dynamic(&inner);
    let frames = inner.frame_count;
    inner.mix_buf.fill(0.0);
    if !available_dynamic.is_null() {
        unsafe { *available_dynamic = avail };
    }
    if !frame_count_per_buffer.is_null() {
        unsafe { *frame_count_per_buffer = frames };
    }
    S_OK
}

unsafe extern "win64" fn sas_end_updating_audio_objects(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let Ok(mut inner) = obj.state.inner.lock() else {
        return S_OK;
    };
    let frames = inner.frame_count as usize;
    if inner.mix_buf.len() < frames * 2 {
        inner.mix_buf.resize(frames * 2, 0.0);
    }
    let objects = inner.objects.clone();
    for o in &objects {
        let Ok(mut d) = o.lock() else {
            continue;
        };
        if !d.written {
            continue;
        }
        let (base_l, base_r) = match d.obj_type {
            AUDIO_OBJECT_TYPE_FRONT_LEFT => (1.0f32, 0.0f32),
            AUDIO_OBJECT_TYPE_FRONT_RIGHT => (0.0f32, 1.0f32),
            AUDIO_OBJECT_TYPE_SIDE_LEFT
            | AUDIO_OBJECT_TYPE_BACK_LEFT
            | AUDIO_OBJECT_TYPE_TOP_FRONT_LEFT
            | AUDIO_OBJECT_TYPE_TOP_BACK_LEFT => (0.85f32, 0.15f32),
            AUDIO_OBJECT_TYPE_SIDE_RIGHT
            | AUDIO_OBJECT_TYPE_BACK_RIGHT
            | AUDIO_OBJECT_TYPE_TOP_FRONT_RIGHT
            | AUDIO_OBJECT_TYPE_TOP_BACK_RIGHT => (0.15f32, 0.85f32),
            _ => (0.707_106_77f32, 0.707_106_77f32),
        };
        let gain_l = base_l * d.volume;
        let gain_r = base_r * d.volume;
        let count = d
            .eos_frames
            .map(|f| (f as usize).min(frames))
            .unwrap_or(frames)
            .min(d.samples.len());
        for i in 0..count {
            let s = d.samples[i];
            inner.mix_buf[i * 2] += s * gain_l;
            inner.mix_buf[i * 2 + 1] += s * gain_r;
        }
        d.written = false;
    }
    inner
        .objects
        .retain(|o| o.lock().map(|d| !d.end_of_stream).unwrap_or(false));
    if inner.stream != 0 {
        if let Some(api) = load_sdl_audio() {
            let byte_len = (frames * 2 * std::mem::size_of::<f32>()) as c_int;
            let _ = unsafe {
                (api.put_audio_stream_data)(
                    inner.stream as *mut c_void,
                    inner.mix_buf.as_ptr().cast(),
                    byte_len,
                )
            };
        }
    }
    obj.state
        .clock_state
        .frames_written
        .fetch_add(frames as u64, Ordering::Relaxed);
    S_OK
}

unsafe extern "win64" fn sas_activate_spatial_audio_object(
    this: *mut c_void,
    obj_type: u32,
    audio_object: *mut *mut c_void,
) -> i32 {
    if audio_object.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let Ok(mut inner) = obj.state.inner.lock() else {
        unsafe { *audio_object = ptr::null_mut() };
        return E_POINTER;
    };
    let data = Arc::new(Mutex::new(SpatialObjData {
        obj_type,
        active: true,
        end_of_stream: false,
        eos_frames: None,
        written: false,
        volume: 1.0,
        position: [0.0, 0.0, -1.0],
        samples: vec![0.0f32; inner.frame_count as usize],
    }));
    inner.objects.push(Arc::clone(&data));
    let item = Box::new(SpatialAudioObjectObj {
        vtbl: &SPATIAL_AUDIO_OBJECT_VTBL,
        refs: AtomicU32::new(1),
        data,
        stream: Arc::downgrade(&obj.state),
    });
    unsafe { *audio_object = Box::into_raw(item).cast() };
    S_OK
}

#[repr(C)]
struct SpatialAudioObjectVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    get_buffer: unsafe extern "win64" fn(*mut c_void, *mut *mut u8, *mut u32) -> i32,
    set_end_of_stream: unsafe extern "win64" fn(*mut c_void, u32) -> i32,
    is_active: unsafe extern "win64" fn(*mut c_void, *mut i32) -> i32,
    get_audio_object_type: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    set_position: unsafe extern "win64" fn(*mut c_void, f32, f32, f32) -> i32,
    set_volume: unsafe extern "win64" fn(*mut c_void, f32) -> i32,
}

#[repr(C)]
struct SpatialAudioObjectObj {
    vtbl: *const SpatialAudioObjectVtbl,
    refs: AtomicU32,
    data: Arc<Mutex<SpatialObjData>>,
    stream: std::sync::Weak<SpatialAudioStreamState>,
}

static SPATIAL_AUDIO_OBJECT_VTBL: SpatialAudioObjectVtbl = SpatialAudioObjectVtbl {
    query_interface: sao_qi,
    add_ref: sao_add_ref,
    release: sao_release,
    get_buffer: sao_get_buffer,
    set_end_of_stream: sao_set_end_of_stream,
    is_active: sao_is_active,
    get_audio_object_type: sao_get_audio_object_type,
    set_position: sao_set_position,
    set_volume: sao_set_volume,
};

unsafe extern "win64" fn sao_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN
            || id == IID_ISPATIAL_AUDIO_OBJECT_BASE
            || id == IID_ISPATIAL_AUDIO_OBJECT
        {
            unsafe {
                *ppv = this;
                sao_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

unsafe extern "win64" fn sao_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "win64" fn sao_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        let boxed = unsafe { Box::from_raw(this as *mut SpatialAudioObjectObj) };
        if let Some(stream) = boxed.stream.upgrade() {
            if let Ok(mut inner) = stream.inner.lock() {
                inner.objects.retain(|o| !Arc::ptr_eq(o, &boxed.data));
            }
        }
        drop(boxed);
    }
    prev - 1
}

unsafe extern "win64" fn sao_get_buffer(
    this: *mut c_void,
    buffer: *mut *mut u8,
    buffer_length: *mut u32,
) -> i32 {
    if buffer.is_null() || buffer_length.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    let Ok(mut d) = obj.data.lock() else {
        return E_POINTER;
    };
    d.written = true;
    unsafe {
        *buffer = d.samples.as_mut_ptr().cast::<u8>();
        *buffer_length = (d.samples.len() * std::mem::size_of::<f32>()) as u32;
    }
    S_OK
}

unsafe extern "win64" fn sao_set_end_of_stream(this: *mut c_void, frame_count: u32) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    if let Ok(mut d) = obj.data.lock() {
        d.active = false;
        d.end_of_stream = true;
        d.eos_frames = Some(frame_count);
    }
    S_OK
}

unsafe extern "win64" fn sao_is_active(this: *mut c_void, is_active: *mut i32) -> i32 {
    if is_active.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    let active = obj.data.lock().map(|d| d.active).unwrap_or(false);
    unsafe { *is_active = if active { 1 } else { 0 } };
    S_OK
}

unsafe extern "win64" fn sao_get_audio_object_type(
    this: *mut c_void,
    obj_type: *mut u32,
) -> i32 {
    if obj_type.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    let ty = obj.data.lock().map(|d| d.obj_type).unwrap_or(0);
    unsafe { *obj_type = ty };
    S_OK
}

unsafe extern "win64" fn sao_set_position(this: *mut c_void, x: f32, y: f32, z: f32) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    if let Ok(mut d) = obj.data.lock() {
        d.position = [x, y, z];
    }
    S_OK
}

unsafe extern "win64" fn sao_set_volume(this: *mut c_void, volume: f32) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    if let Ok(mut d) = obj.data.lock() {
        d.volume = volume;
    }
    S_OK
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
struct XAudio2VoiceDetails {
    creation_flags: u32,
    active_flags: u32,
    input_channels: u32,
    input_sample_rate: u32,
}

const XAUDIO2_END_OF_STREAM: u32 = 0x0040;
const XAUDIO2_QUANTUM_US: u64 = 5_333;

#[repr(C)]
struct XAudio2EngineCallbackVtbl {
    on_processing_pass_start: unsafe extern "win64" fn(*mut c_void),
    on_processing_pass_end: unsafe extern "win64" fn(*mut c_void),
    #[allow(dead_code)]
    on_critical_error: unsafe extern "win64" fn(*mut c_void, i32),
}

#[repr(C)]
struct XAudio2VoiceCallbackVtbl {
    on_voice_processing_pass_start: unsafe extern "win64" fn(*mut c_void, u32),
    on_voice_processing_pass_end: unsafe extern "win64" fn(*mut c_void),
    on_stream_end: unsafe extern "win64" fn(*mut c_void),
    on_buffer_start: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    on_buffer_end: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    #[allow(dead_code)]
    on_loop_end: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    #[allow(dead_code)]
    on_voice_error: unsafe extern "win64" fn(*mut c_void, *mut c_void, i32),
}

struct QueuedVoiceBuffer {
    context: usize,
    remaining_frames: u64,
    started: bool,
    end_of_stream: bool,
}

struct XAudio2SourceVoiceState {
    channels: u32,
    sample_rate: u32,
    bits_per_sample: u16,
    stream: usize,
    callback: AtomicUsize,
    started: AtomicBool,
    destroyed: AtomicBool,
    samples_played: AtomicU64,
    queued_buffers: Mutex<VecDeque<QueuedVoiceBuffer>>,
    callback_lock: Mutex<()>,
    engine: Arc<XAudio2EngineState>,
}

struct XAudio2EngineState {
    running: AtomicBool,
    closed: AtomicBool,
    thread_spawned: AtomicBool,
    engine_tid: AtomicU64,
    engine_cb_lock: Mutex<()>,
    engine_callbacks: Mutex<Vec<usize>>,
    source_voices: Mutex<Vec<Arc<XAudio2SourceVoiceState>>>,
    thread_handle: Mutex<Option<JoinHandle<()>>>,
}

fn ensure_xaudio2_engine_thread(state: &Arc<XAudio2EngineState>) {
    if state.closed.load(Ordering::Acquire) || state.thread_spawned.swap(true, Ordering::AcqRel) {
        return;
    }
    let thread_state = Arc::clone(state);
    match std::thread::Builder::new()
        .name("xaudio2-engine".to_owned())
        .spawn(move || {
            let _ = larp_loader::linux::teb::init_thread_teb();
            let tid = unsafe { libc::syscall(libc::SYS_gettid) as u64 };
            thread_state.engine_tid.store(tid, Ordering::Release);
            while !thread_state.closed.load(Ordering::Acquire) {
                if thread_state.running.load(Ordering::Acquire) {
                    pump_xaudio2_quantum(&thread_state);
                }
                std::thread::sleep(Duration::from_micros(XAUDIO2_QUANTUM_US));
            }
            thread_state.engine_tid.store(0, Ordering::Release);
        }) {
        Ok(handle) => {
            if let Ok(mut slot) = state.thread_handle.lock() {
                *slot = Some(handle);
            }
        }
        Err(_) => {
            state.thread_spawned.store(false, Ordering::Release);
        }
    }
}

fn pump_xaudio2_quantum(state: &XAudio2EngineState) {
    {
        let _cb_guard = state.engine_cb_lock.lock().unwrap_or_else(|e| e.into_inner());
        let start_cbs: Vec<usize> = state
            .engine_callbacks
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        for cb in start_cbs {
            if cb != 0 {
                let cb_ptr = cb as *mut *const XAudio2EngineCallbackVtbl;
                let vtbl = unsafe { *cb_ptr };
                if !vtbl.is_null() {
                    unsafe { ((*vtbl).on_processing_pass_start)(cb_ptr.cast()) };
                }
            }
        }
    }

    let voices: Vec<Arc<XAudio2SourceVoiceState>> = state
        .source_voices
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    for voice in voices {
        let _voice_guard = voice.callback_lock.lock().unwrap_or_else(|e| e.into_inner());
        if voice.destroyed.load(Ordering::Acquire) || !voice.started.load(Ordering::Acquire) {
            continue;
        }
        let quantum_frames = ((voice.sample_rate as u64) * 256 / 48_000).max(1);
        let frame_bytes = (voice.channels as usize) * ((voice.bits_per_sample as usize) / 8).max(2);
        let quantum_bytes = (quantum_frames as usize).saturating_mul(frame_bytes) as u32;

        let cb = voice.callback.load(Ordering::Acquire);
        if cb != 0 {
            let cb_ptr = cb as *mut *const XAudio2VoiceCallbackVtbl;
            let vtbl = unsafe { *cb_ptr };
            if !vtbl.is_null() {
                unsafe { ((*vtbl).on_voice_processing_pass_start)(cb_ptr.cast(), quantum_bytes) };
            }
        }

        let mut started_ctxs = Vec::new();
        let mut ended = Vec::new();
        let mut frames_consumed = 0u64;
        if let Ok(mut q) = voice.queued_buffers.lock() {
            let mut budget = quantum_frames;
            if voice.stream != 0
                && frame_bytes > 0
                && let Some(api) = load_sdl_audio()
            {
                let sdl_queued_bytes =
                    unsafe { (api.get_audio_stream_queued)(voice.stream as *mut c_void) }.max(0)
                        as usize;
                let sdl_queued_frames = (sdl_queued_bytes / frame_bytes) as u64;
                let logical_remaining: u64 = q.iter().map(|b| b.remaining_frames).sum();
                if sdl_queued_frames > logical_remaining.saturating_add(quantum_frames * 4) {
                    budget = 0;
                }
            }
            while let Some(front) = q.front_mut() {
                if !front.started {
                    front.started = true;
                    started_ctxs.push(front.context);
                }
                if front.remaining_frames == 0 {
                    if let Some(buf) = q.pop_front() {
                        ended.push((buf.context, buf.end_of_stream));
                    }
                    continue;
                }
                if budget == 0 {
                    break;
                }
                let take = front.remaining_frames.min(budget);
                front.remaining_frames -= take;
                budget -= take;
                frames_consumed = frames_consumed.saturating_add(take);
                if front.remaining_frames == 0 {
                    if let Some(buf) = q.pop_front() {
                        ended.push((buf.context, buf.end_of_stream));
                    }
                } else {
                    break;
                }
            }
        }

        if frames_consumed > 0 {
            voice
                .samples_played
                .fetch_add(frames_consumed, Ordering::Relaxed);
        }

        for ctx in started_ctxs {
            if voice.destroyed.load(Ordering::Acquire) {
                break;
            }
            let cb = voice.callback.load(Ordering::Acquire);
            if cb != 0 {
                let cb_ptr = cb as *mut *const XAudio2VoiceCallbackVtbl;
                let vtbl = unsafe { *cb_ptr };
                if !vtbl.is_null() {
                    unsafe { ((*vtbl).on_buffer_start)(cb_ptr.cast(), ctx as *mut c_void) };
                }
            }
        }

        for (ctx, end_of_stream) in ended {
            if voice.destroyed.load(Ordering::Acquire) {
                break;
            }
            let cb = voice.callback.load(Ordering::Acquire);
            if cb != 0 {
                let cb_ptr = cb as *mut *const XAudio2VoiceCallbackVtbl;
                let vtbl = unsafe { *cb_ptr };
                if !vtbl.is_null() {
                    unsafe { ((*vtbl).on_buffer_end)(cb_ptr.cast(), ctx as *mut c_void) };
                    if end_of_stream {
                        unsafe { ((*vtbl).on_stream_end)(cb_ptr.cast()) };
                    }
                }
            }
        }

        if !voice.destroyed.load(Ordering::Acquire) {
            let cb = voice.callback.load(Ordering::Acquire);
            if cb != 0 {
                let cb_ptr = cb as *mut *const XAudio2VoiceCallbackVtbl;
                let vtbl = unsafe { *cb_ptr };
                if !vtbl.is_null() {
                    unsafe { ((*vtbl).on_voice_processing_pass_end)(cb_ptr.cast()) };
                }
            }
        }
    }

    {
        let _cb_guard = state.engine_cb_lock.lock().unwrap_or_else(|e| e.into_inner());
        let end_cbs: Vec<usize> = state
            .engine_callbacks
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        for cb in end_cbs {
            if cb != 0 {
                let cb_ptr = cb as *mut *const XAudio2EngineCallbackVtbl;
                let vtbl = unsafe { *cb_ptr };
                if !vtbl.is_null() {
                    unsafe { ((*vtbl).on_processing_pass_end)(cb_ptr.cast()) };
                }
            }
        }
    }
}

#[repr(C)]
struct XAudio2Vtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    register_for_callbacks: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32,
    unregister_for_callbacks: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    create_mastering_voice: unsafe extern "win64" fn(
        *mut c_void,
        *mut *mut c_void,
        u32,
        u32,
        u32,
        *const u16,
        *const c_void,
        u32,
    ) -> i32,
    create_submix_voice: unsafe extern "win64" fn(
        *mut c_void,
        *mut *mut c_void,
        u32,
        u32,
        u32,
        u32,
        *const c_void,
        *const c_void,
    ) -> i32,
    create_source_voice: unsafe extern "win64" fn(
        *mut c_void,
        *mut *mut c_void,
        *const WaveFormatEx,
        u32,
        f32,
        *mut c_void,
        *const c_void,
        *const c_void,
    ) -> i32,
    start_engine: unsafe extern "win64" fn(*mut c_void) -> i32,
    stop_engine: unsafe extern "win64" fn(*mut c_void),
    commit_changes: unsafe extern "win64" fn(*mut c_void, u32) -> i32,
    get_performance_data: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    set_debug_configuration: unsafe extern "win64" fn(*mut c_void, *const c_void, *mut c_void),
}

#[repr(C)]
struct XAudio2Obj {
    vtbl: *const XAudio2Vtbl,
    refs: AtomicU32,
    state: Arc<XAudio2EngineState>,
}

static XAUDIO2_VTBL: XAudio2Vtbl = XAudio2Vtbl {
    query_interface: xa2_qi,
    add_ref: xa2_add_ref,
    release: xa2_release,
    register_for_callbacks: xa2_reg_cb,
    unregister_for_callbacks: xa2_unreg_cb,
    create_mastering_voice: xa2_create_mastering,
    create_submix_voice: xa2_create_submix,
    create_source_voice: xa2_create_source,
    start_engine: xa2_start_engine,
    stop_engine: xa2_stop_engine,
    commit_changes: xa2_commit_changes,
    get_performance_data: xa2_get_perf,
    set_debug_configuration: xa2_set_debug,
};

unsafe extern "win64" fn xa2_qi(
    this: *mut c_void,
    _riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    unsafe {
        *ppv = this;
        xa2_add_ref(this);
    }
    S_OK
}

unsafe extern "win64" fn xa2_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "win64" fn xa2_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        let boxed = unsafe { Box::from_raw(this as *mut XAudio2Obj) };
        boxed.state.running.store(false, Ordering::Release);
        boxed.state.closed.store(true, Ordering::Release);
        let handle = boxed
            .state
            .thread_handle
            .lock()
            .ok()
            .and_then(|mut slot| slot.take());
        if let Some(h) = handle {
            if h.thread().id() != std::thread::current().id() {
                let _ = h.join();
            }
        }
        drop(boxed);
    }
    prev - 1
}

unsafe extern "win64" fn xa2_reg_cb(this: *mut c_void, cb: *mut c_void) -> i32 {
    tracing::debug!(cb = cb as usize, "IXAudio2::RegisterForCallbacks");
    if cb.is_null() {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    if let Ok(mut list) = obj.state.engine_callbacks.lock() {
        let addr = cb as usize;
        if !list.contains(&addr) {
            list.push(addr);
        }
    }
    if obj.state.running.load(Ordering::Acquire) {
        ensure_xaudio2_engine_thread(&obj.state);
    }
    S_OK
}

unsafe extern "win64" fn xa2_unreg_cb(this: *mut c_void, cb: *mut c_void) {
    if cb.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    if let Ok(mut list) = obj.state.engine_callbacks.lock() {
        let addr = cb as usize;
        list.retain(|&x| x != addr);
    }
    let cur_tid = unsafe { libc::syscall(libc::SYS_gettid) as u64 };
    if obj.state.engine_tid.load(Ordering::Acquire) != cur_tid {
        let _drain = obj
            .state
            .engine_cb_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
    }
}

unsafe extern "win64" fn xa2_create_mastering(
    _this: *mut c_void,
    pp_voice: *mut *mut c_void,
    channels: u32,
    sample_rate: u32,
    _flags: u32,
    _device_id: *const u16,
    _effect_chain: *const c_void,
    _category: u32,
) -> i32 {
    if pp_voice.is_null() {
        return E_POINTER;
    }
    let ch = if channels == 0 { 2 } else { channels };
    let rate = if sample_rate == 0 {
        48_000
    } else {
        sample_rate
    };
    let voice = Box::new(XAudio2MasteringVoiceObj {
        vtbl: &XAUDIO2_MASTERING_VTBL,
        channels: ch,
        sample_rate: rate,
        volume: Mutex::new(1.0),
    });
    unsafe { *pp_voice = Box::into_raw(voice).cast() };
    S_OK
}

unsafe extern "win64" fn xa2_create_submix(
    this: *mut c_void,
    pp_voice: *mut *mut c_void,
    channels: u32,
    sample_rate: u32,
    flags: u32,
    _stage: u32,
    _send_list: *const c_void,
    effect_chain: *const c_void,
) -> i32 {
    unsafe {
        xa2_create_mastering(
            this,
            pp_voice,
            channels,
            sample_rate,
            flags,
            ptr::null(),
            effect_chain,
            0,
        )
    }
}

unsafe extern "win64" fn xa2_create_source(
    this: *mut c_void,
    pp_voice: *mut *mut c_void,
    p_format: *const WaveFormatEx,
    _flags: u32,
    _max_freq_ratio: f32,
    p_callback: *mut c_void,
    _send_list: *const c_void,
    _effect_chain: *const c_void,
) -> i32 {
    if pp_voice.is_null() {
        return E_POINTER;
    }
    let engine = unsafe { &*(this as *const XAudio2Obj) };
    let (sample_rate, channels, bits, is_float) = if p_format.is_null() {
        (48_000u32, 2u16, 16u16, false)
    } else {
        let fmt = unsafe { ptr::read_unaligned(p_format) };
        let float =
            fmt.w_format_tag == 3 || (fmt.w_format_tag == 0xFFFE && fmt.w_bits_per_sample == 32);
        (
            fmt.n_samples_per_sec.max(8000),
            fmt.n_channels.max(1),
            fmt.w_bits_per_sample.max(16),
            float,
        )
    };
    let stream = open_sdl_stream(sample_rate, channels, is_float) as usize;
    let voice_state = Arc::new(XAudio2SourceVoiceState {
        channels: channels as u32,
        sample_rate,
        bits_per_sample: bits,
        stream,
        callback: AtomicUsize::new(p_callback as usize),
        started: AtomicBool::new(false),
        destroyed: AtomicBool::new(false),
        samples_played: AtomicU64::new(0),
        queued_buffers: Mutex::new(VecDeque::new()),
        callback_lock: Mutex::new(()),
        engine: Arc::clone(&engine.state),
    });
    if let Ok(mut list) = engine.state.source_voices.lock() {
        list.push(Arc::clone(&voice_state));
    }
    let voice = Box::new(XAudio2SourceVoiceObj {
        vtbl: &XAUDIO2_SOURCE_VTBL,
        state: voice_state,
        volume: Mutex::new(1.0),
        freq_ratio: Mutex::new(1.0),
    });
    unsafe { *pp_voice = Box::into_raw(voice).cast() };
    S_OK
}

unsafe extern "win64" fn xa2_start_engine(this: *mut c_void) -> i32 {
    tracing::debug!("IXAudio2::StartEngine");
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    obj.state.running.store(true, Ordering::Release);
    ensure_xaudio2_engine_thread(&obj.state);
    S_OK
}

unsafe extern "win64" fn xa2_stop_engine(this: *mut c_void) {
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    obj.state.running.store(false, Ordering::Release);
}

unsafe extern "win64" fn xa2_commit_changes(_this: *mut c_void, _op_set: u32) -> i32 {
    S_OK
}

unsafe extern "win64" fn xa2_get_perf(_this: *mut c_void, p_perf: *mut c_void) {
    if !p_perf.is_null() {
        unsafe { ptr::write_bytes(p_perf.cast::<u8>(), 0, 64) };
    }
}

unsafe extern "win64" fn xa2_set_debug(
    _this: *mut c_void,
    _cfg: *const c_void,
    _reserved: *mut c_void,
) {
}

#[repr(C)]
struct XAudio2MasteringVtbl {
    get_voice_details: unsafe extern "win64" fn(*mut c_void, *mut XAudio2VoiceDetails),
    set_output_voices: unsafe extern "win64" fn(*mut c_void, *const c_void) -> i32,
    set_effect_chain: unsafe extern "win64" fn(*mut c_void, *const c_void) -> i32,
    enable_effect: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
    disable_effect: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
    get_effect_state: unsafe extern "win64" fn(*mut c_void, u32, *mut i32),
    set_effect_parameters:
        unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32, u32) -> i32,
    get_effect_parameters: unsafe extern "win64" fn(*mut c_void, u32, *mut c_void, u32) -> i32,
    set_filter_parameters: unsafe extern "win64" fn(*mut c_void, *const c_void, u32) -> i32,
    get_filter_parameters: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    set_output_filter_parameters:
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *const c_void, u32) -> i32,
    get_output_filter_parameters: unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void),
    set_volume: unsafe extern "win64" fn(*mut c_void, f32, u32) -> i32,
    get_volume: unsafe extern "win64" fn(*mut c_void, *mut f32),
    set_channel_volumes: unsafe extern "win64" fn(*mut c_void, u32, *const f32, u32) -> i32,
    get_channel_volumes: unsafe extern "win64" fn(*mut c_void, u32, *mut f32),
    set_output_matrix:
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, *const f32, u32) -> i32,
    get_output_matrix: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, *mut f32),
    destroy_voice: unsafe extern "win64" fn(*mut c_void),
    get_channel_mask: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
}

#[repr(C)]
struct XAudio2MasteringVoiceObj {
    vtbl: *const XAudio2MasteringVtbl,
    channels: u32,
    sample_rate: u32,
    volume: Mutex<f32>,
}

static XAUDIO2_MASTERING_VTBL: XAudio2MasteringVtbl = XAudio2MasteringVtbl {
    get_voice_details: mv_get_details,
    set_output_voices: voice_ok_1,
    set_effect_chain: voice_ok_1,
    enable_effect: voice_ok_2,
    disable_effect: voice_ok_2,
    get_effect_state: voice_noop_effect_state,
    set_effect_parameters: voice_ok_4,
    get_effect_parameters: voice_ok_3,
    set_filter_parameters: voice_ok_filter,
    get_filter_parameters: voice_noop_ptr,
    set_output_filter_parameters: voice_ok_out_filter,
    get_output_filter_parameters: voice_noop_2ptr,
    set_volume: mv_set_volume,
    get_volume: mv_get_volume,
    set_channel_volumes: voice_ok_ch_vol,
    get_channel_volumes: voice_noop_ch_vol,
    set_output_matrix: voice_ok_matrix,
    get_output_matrix: voice_noop_matrix,
    destroy_voice: mv_destroy,
    get_channel_mask: mv_get_channel_mask,
};

#[repr(C)]
struct XAudio2SourceVtbl {
    get_voice_details: unsafe extern "win64" fn(*mut c_void, *mut XAudio2VoiceDetails),
    set_output_voices: unsafe extern "win64" fn(*mut c_void, *const c_void) -> i32,
    set_effect_chain: unsafe extern "win64" fn(*mut c_void, *const c_void) -> i32,
    enable_effect: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
    disable_effect: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
    get_effect_state: unsafe extern "win64" fn(*mut c_void, u32, *mut i32),
    set_effect_parameters:
        unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32, u32) -> i32,
    get_effect_parameters: unsafe extern "win64" fn(*mut c_void, u32, *mut c_void, u32) -> i32,
    set_filter_parameters: unsafe extern "win64" fn(*mut c_void, *const c_void, u32) -> i32,
    get_filter_parameters: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    set_output_filter_parameters:
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *const c_void, u32) -> i32,
    get_output_filter_parameters: unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void),
    set_volume: unsafe extern "win64" fn(*mut c_void, f32, u32) -> i32,
    get_volume: unsafe extern "win64" fn(*mut c_void, *mut f32),
    set_channel_volumes: unsafe extern "win64" fn(*mut c_void, u32, *const f32, u32) -> i32,
    get_channel_volumes: unsafe extern "win64" fn(*mut c_void, u32, *mut f32),
    set_output_matrix:
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, *const f32, u32) -> i32,
    get_output_matrix: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, *mut f32),
    destroy_voice: unsafe extern "win64" fn(*mut c_void),
    start: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
    stop: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
    submit_source_buffer:
        unsafe extern "win64" fn(*mut c_void, *const XAudio2Buffer, *const c_void) -> i32,
    flush_source_buffers: unsafe extern "win64" fn(*mut c_void) -> i32,
    discontinuity: unsafe extern "win64" fn(*mut c_void) -> i32,
    exit_loop: unsafe extern "win64" fn(*mut c_void, u32) -> i32,
    get_state: unsafe extern "win64" fn(*mut c_void, *mut XAudio2VoiceState, u32),
    set_frequency_ratio: unsafe extern "win64" fn(*mut c_void, f32, u32) -> i32,
    get_frequency_ratio: unsafe extern "win64" fn(*mut c_void, *mut f32),
    set_source_sample_rate: unsafe extern "win64" fn(*mut c_void, u32) -> i32,
}

#[repr(C)]
struct XAudio2SourceVoiceObj {
    vtbl: *const XAudio2SourceVtbl,
    state: Arc<XAudio2SourceVoiceState>,
    volume: Mutex<f32>,
    freq_ratio: Mutex<f32>,
}

static XAUDIO2_SOURCE_VTBL: XAudio2SourceVtbl = XAudio2SourceVtbl {
    get_voice_details: sv_get_details,
    set_output_voices: voice_ok_1,
    set_effect_chain: voice_ok_1,
    enable_effect: voice_ok_2,
    disable_effect: voice_ok_2,
    get_effect_state: voice_noop_effect_state,
    set_effect_parameters: voice_ok_4,
    get_effect_parameters: voice_ok_3,
    set_filter_parameters: voice_ok_filter,
    get_filter_parameters: voice_noop_ptr,
    set_output_filter_parameters: voice_ok_out_filter,
    get_output_filter_parameters: voice_noop_2ptr,
    set_volume: sv_set_volume,
    get_volume: sv_get_volume,
    set_channel_volumes: voice_ok_ch_vol,
    get_channel_volumes: voice_noop_ch_vol,
    set_output_matrix: voice_ok_matrix,
    get_output_matrix: voice_noop_matrix,
    destroy_voice: sv_destroy,
    start: sv_start,
    stop: sv_stop,
    submit_source_buffer: sv_submit_buffer,
    flush_source_buffers: sv_flush,
    discontinuity: sv_ok_0,
    exit_loop: sv_ok_1,
    get_state: sv_get_state,
    set_frequency_ratio: sv_set_freq_ratio,
    get_frequency_ratio: sv_get_freq_ratio,
    set_source_sample_rate: sv_ok_1,
};

unsafe extern "win64" fn voice_ok_1(_this: *mut c_void, _a: *const c_void) -> i32 {
    S_OK
}

unsafe extern "win64" fn voice_ok_2(_this: *mut c_void, _a: u32, _b: u32) -> i32 {
    S_OK
}

unsafe extern "win64" fn voice_ok_3(_this: *mut c_void, _a: u32, _b: *mut c_void, _c: u32) -> i32 {
    S_OK
}

unsafe extern "win64" fn voice_ok_4(
    _this: *mut c_void,
    _a: u32,
    _b: *const c_void,
    _c: u32,
    _d: u32,
) -> i32 {
    S_OK
}

unsafe extern "win64" fn voice_ok_filter(_this: *mut c_void, _p: *const c_void, _op: u32) -> i32 {
    S_OK
}

unsafe extern "win64" fn voice_ok_out_filter(
    _this: *mut c_void,
    _dest: *mut c_void,
    _p: *const c_void,
    _op: u32,
) -> i32 {
    S_OK
}

unsafe extern "win64" fn voice_ok_ch_vol(
    _this: *mut c_void,
    _ch: u32,
    _vols: *const f32,
    _op: u32,
) -> i32 {
    S_OK
}

unsafe extern "win64" fn voice_ok_matrix(
    _this: *mut c_void,
    _dest: *mut c_void,
    _src: u32,
    _dst: u32,
    _m: *const f32,
    _op: u32,
) -> i32 {
    S_OK
}

unsafe extern "win64" fn voice_noop_effect_state(_this: *mut c_void, _idx: u32, enabled: *mut i32) {
    if !enabled.is_null() {
        unsafe { *enabled = 0 };
    }
}

unsafe extern "win64" fn voice_noop_ptr(_this: *mut c_void, _p: *mut c_void) {}

unsafe extern "win64" fn voice_noop_2ptr(_this: *mut c_void, _a: *mut c_void, _b: *mut c_void) {}

unsafe extern "win64" fn voice_noop_ch_vol(_this: *mut c_void, ch: u32, vols: *mut f32) {
    if !vols.is_null() {
        for i in 0..ch as usize {
            unsafe { *vols.add(i) = 1.0 };
        }
    }
}

unsafe extern "win64" fn voice_noop_matrix(
    _this: *mut c_void,
    _dest: *mut c_void,
    _src: u32,
    _dst: u32,
    _m: *mut f32,
) {
}

unsafe extern "win64" fn mv_get_details(this: *mut c_void, details: *mut XAudio2VoiceDetails) {
    if details.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2MasteringVoiceObj) };
    unsafe {
        *details = XAudio2VoiceDetails {
            creation_flags: 0,
            active_flags: 0,
            input_channels: obj.channels,
            input_sample_rate: obj.sample_rate,
        };
    }
}

unsafe extern "win64" fn mv_set_volume(this: *mut c_void, vol: f32, _op: u32) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2MasteringVoiceObj) };
    if let Ok(mut v) = obj.volume.lock() {
        *v = vol;
    }
    S_OK
}

unsafe extern "win64" fn mv_get_volume(this: *mut c_void, p_vol: *mut f32) {
    if p_vol.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2MasteringVoiceObj) };
    let vol = obj.volume.lock().map(|v| *v).unwrap_or(1.0);
    unsafe { *p_vol = vol };
}

unsafe extern "win64" fn mv_destroy(this: *mut c_void) {
    drop(unsafe { Box::from_raw(this as *mut XAudio2MasteringVoiceObj) });
}

unsafe extern "win64" fn mv_get_channel_mask(_this: *mut c_void, p_mask: *mut u32) -> i32 {
    if !p_mask.is_null() {
        unsafe { *p_mask = 0x3 };
    }
    S_OK
}

unsafe extern "win64" fn sv_get_details(this: *mut c_void, details: *mut XAudio2VoiceDetails) {
    if details.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    unsafe {
        *details = XAudio2VoiceDetails {
            creation_flags: 0,
            active_flags: 0,
            input_channels: obj.state.channels,
            input_sample_rate: obj.state.sample_rate,
        };
    }
}

unsafe extern "win64" fn sv_set_volume(this: *mut c_void, vol: f32, _op: u32) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    if let Ok(mut v) = obj.volume.lock() {
        *v = vol;
    }
    S_OK
}

unsafe extern "win64" fn sv_get_volume(this: *mut c_void, p_vol: *mut f32) {
    if p_vol.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    let vol = obj.volume.lock().map(|v| *v).unwrap_or(1.0);
    unsafe { *p_vol = vol };
}

unsafe extern "win64" fn sv_destroy(this: *mut c_void) {
    let obj = unsafe { Box::from_raw(this as *mut XAudio2SourceVoiceObj) };
    obj.state.destroyed.store(true, Ordering::Release);
    obj.state.started.store(false, Ordering::Release);
    obj.state.callback.store(0, Ordering::Release);
    if let Ok(mut list) = obj.state.engine.source_voices.lock() {
        list.retain(|v| !Arc::ptr_eq(v, &obj.state));
    }
    let cur_tid = unsafe { libc::syscall(libc::SYS_gettid) as u64 };
    if obj.state.engine.engine_tid.load(Ordering::Acquire) != cur_tid {
        let _drain = obj
            .state
            .callback_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
    }
    if obj.state.stream != 0 {
        if let Some(api) = load_sdl_audio() {
            unsafe { (api.destroy_audio_stream)(obj.state.stream as *mut c_void) };
        }
    }
}

unsafe extern "win64" fn sv_start(this: *mut c_void, _flags: u32, _op: u32) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    obj.state.started.store(true, Ordering::Release);
    if obj.state.stream != 0 {
        if let Some(api) = load_sdl_audio() {
            let _ = unsafe { (api.resume_audio_stream_device)(obj.state.stream as *mut c_void) };
        }
    }
    if obj.state.engine.running.load(Ordering::Acquire) {
        ensure_xaudio2_engine_thread(&obj.state.engine);
    }
    S_OK
}

unsafe extern "win64" fn sv_stop(this: *mut c_void, _flags: u32, _op: u32) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    obj.state.started.store(false, Ordering::Release);
    if obj.state.stream != 0 {
        if let Some(api) = load_sdl_audio() {
            let _ = unsafe { (api.pause_audio_stream_device)(obj.state.stream as *mut c_void) };
        }
    }
    S_OK
}

unsafe extern "win64" fn sv_submit_buffer(
    this: *mut c_void,
    p_buffer: *const XAudio2Buffer,
    _p_wmwa: *const c_void,
) -> i32 {
    if p_buffer.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    let buf = unsafe { &*p_buffer };
    let bytes = buf.audio_bytes as usize;
    let frame_bytes =
        (obj.state.channels as usize) * ((obj.state.bits_per_sample as usize) / 8).max(2);
    let frames = if frame_bytes > 0 {
        (bytes / frame_bytes) as u64
    } else {
        0
    };
    let mut q = obj
        .state
        .queued_buffers
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !buf.p_audio_data.is_null() && bytes > 0 && obj.state.stream != 0 {
        if let Some(api) = load_sdl_audio() {
            let ok = unsafe {
                (api.put_audio_stream_data)(
                    obj.state.stream as *mut c_void,
                    buf.p_audio_data.cast(),
                    bytes as c_int,
                )
            };
            if !ok {
                return E_FAIL;
            }
        }
    }
    q.push_back(QueuedVoiceBuffer {
        context: buf.p_context as usize,
        remaining_frames: frames,
        started: false,
        end_of_stream: (buf.flags & XAUDIO2_END_OF_STREAM) != 0,
    });
    S_OK
}

unsafe extern "win64" fn sv_flush(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    let mut q = obj
        .state
        .queued_buffers
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if obj.state.stream != 0 {
        if let Some(api) = load_sdl_audio() {
            let _ = unsafe { (api.clear_audio_stream)(obj.state.stream as *mut c_void) };
        }
    }
    q.clear();
    S_OK
}

unsafe extern "win64" fn sv_ok_0(_this: *mut c_void) -> i32 {
    S_OK
}

unsafe extern "win64" fn sv_ok_1(_this: *mut c_void, _a: u32) -> i32 {
    S_OK
}

unsafe extern "win64" fn sv_get_state(
    this: *mut c_void,
    p_state: *mut XAudio2VoiceState,
    _flags: u32,
) {
    if p_state.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    let (buffers_queued, current_ctx) = obj
        .state
        .queued_buffers
        .lock()
        .map(|q| {
            (
                q.len() as u32,
                q.front()
                    .map(|b| b.context as *mut c_void)
                    .unwrap_or(ptr::null_mut()),
            )
        })
        .unwrap_or((0, ptr::null_mut()));
    unsafe {
        *p_state = XAudio2VoiceState {
            p_current_buffer_context: current_ctx,
            buffers_queued,
            samples_played: obj.state.samples_played.load(Ordering::Relaxed),
        };
    }
}

unsafe extern "win64" fn sv_set_freq_ratio(this: *mut c_void, ratio: f32, _op: u32) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    if let Ok(mut r) = obj.freq_ratio.lock() {
        *r = ratio;
    }
    S_OK
}

unsafe extern "win64" fn sv_get_freq_ratio(this: *mut c_void, p_ratio: *mut f32) {
    if p_ratio.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    let ratio = obj.freq_ratio.lock().map(|r| *r).unwrap_or(1.0);
    unsafe { *p_ratio = ratio };
}

unsafe extern "win64" fn xaudio2_create(
    pp_xaudio2: *mut *mut c_void,
    flags: u32,
    processor: u32,
) -> i32 {
    tracing::debug!(flags, processor, "XAudio2Create");
    if pp_xaudio2.is_null() {
        return E_POINTER;
    }
    let state = Arc::new(XAudio2EngineState {
        running: AtomicBool::new(true),
        closed: AtomicBool::new(false),
        thread_spawned: AtomicBool::new(false),
        engine_tid: AtomicU64::new(0),
        engine_cb_lock: Mutex::new(()),
        engine_callbacks: Mutex::new(Vec::new()),
        source_voices: Mutex::new(Vec::new()),
        thread_handle: Mutex::new(None),
    });
    let obj = Box::new(XAudio2Obj {
        vtbl: &XAUDIO2_VTBL,
        refs: AtomicU32::new(1),
        state,
    });
    unsafe { *pp_xaudio2 = Box::into_raw(obj).cast() };
    S_OK
}

#[repr(C)]
struct MfStubVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    slots: [unsafe extern "win64" fn(*mut c_void) -> i32; 32],
}

#[repr(C)]
struct MfStubObj {
    vtbl: *const MfStubVtbl,
    refs: AtomicU32,
}

static MF_STUB_VTBL: MfStubVtbl = MfStubVtbl {
    query_interface: mf_stub_qi,
    add_ref: mf_stub_add_ref,
    release: mf_stub_release,
    slots: [mf_stub_method; 32],
};

unsafe extern "win64" fn mf_stub_qi(
    this: *mut c_void,
    _riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    unsafe {
        *ppv = this;
        mf_stub_add_ref(this);
    }
    S_OK
}

unsafe extern "win64" fn mf_stub_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const MfStubObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "win64" fn mf_stub_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const MfStubObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut MfStubObj) });
    }
    prev - 1
}

unsafe extern "win64" fn mf_stub_method(_this: *mut c_void) -> i32 {
    S_FALSE
}

unsafe extern "win64" fn mf_startup(_version: u32, _flags: u32) -> i32 {
    S_OK
}

unsafe extern "win64" fn mf_shutdown() -> i32 {
    S_OK
}

unsafe extern "win64" fn mf_get_system_time() -> i64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    (ts.tv_sec as i64) * 10_000_000 + (ts.tv_nsec as i64) / 100
}

unsafe extern "win64" fn mf_create_attributes(pp_attrs: *mut *mut c_void, _init_size: u32) -> i32 {
    if pp_attrs.is_null() {
        return E_POINTER;
    }
    let obj = Box::new(MfStubObj {
        vtbl: &MF_STUB_VTBL,
        refs: AtomicU32::new(1),
    });
    unsafe { *pp_attrs = Box::into_raw(obj).cast() };
    S_OK
}

unsafe extern "win64" fn mf_create_media_type(pp_type: *mut *mut c_void) -> i32 {
    if pp_type.is_null() {
        return E_POINTER;
    }
    let obj = Box::new(MfStubObj {
        vtbl: &MF_STUB_VTBL,
        refs: AtomicU32::new(1),
    });
    unsafe { *pp_type = Box::into_raw(obj).cast() };
    S_OK
}

unsafe extern "win64" fn mf_create_source_resolver(pp_resolver: *mut *mut c_void) -> i32 {
    if !pp_resolver.is_null() {
        unsafe { *pp_resolver = ptr::null_mut() };
    }
    MF_E_UNSUPPORTED_BYTESTREAM_TYPE
}

unsafe extern "win64" fn mf_create_source_reader_from_media_source(
    _source: *mut c_void,
    _attrs: *mut c_void,
    pp_reader: *mut *mut c_void,
) -> i32 {
    if !pp_reader.is_null() {
        unsafe { *pp_reader = ptr::null_mut() };
    }
    MF_E_UNSUPPORTED_BYTESTREAM_TYPE
}

pub fn resolve(dll: &str, symbol: &larp_pe::ImportSymbol) -> Option<usize> {
    let stem = dll.strip_suffix(".dll").unwrap_or(dll);
    match stem {
        "xaudio2_9" => match symbol {
            larp_pe::ImportSymbol::Ordinal(1) => Some(xaudio2_create as *const () as usize),
            larp_pe::ImportSymbol::Name { name, .. } if name == "XAudio2Create" => {
                Some(xaudio2_create as *const () as usize)
            }
            _ => None,
        },
        "mfplat" => match symbol {
            larp_pe::ImportSymbol::Name { name, .. } => match name.as_str() {
                "MFStartup" => Some(mf_startup as *const () as usize),
                "MFShutdown" => Some(mf_shutdown as *const () as usize),
                "MFGetSystemTime" => Some(mf_get_system_time as *const () as usize),
                "MFCreateAttributes" => Some(mf_create_attributes as *const () as usize),
                "MFCreateMediaType" => Some(mf_create_media_type as *const () as usize),
                "MFCreateSourceResolver" => Some(mf_create_source_resolver as *const () as usize),
                _ => None,
            },
            _ => None,
        },
        "mfreadwrite" => match symbol {
            larp_pe::ImportSymbol::Name { name, .. }
                if name == "MFCreateSourceReaderFromMediaSource" =>
            {
                Some(mf_create_source_reader_from_media_source as *const () as usize)
            }
            _ => None,
        },
        _ => None,
    }
}

use super::*;

pub(super) static SDL_AUDIO: OnceLock<Option<SdlAudioApi>> = OnceLock::new();
pub(super) static SDL_AUDIO_READY: AtomicBool = AtomicBool::new(false);

pub(super) fn load_sdl_audio() -> Option<&'static SdlAudioApi> {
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

pub(super) fn ensure_sdl_audio() -> Option<&'static SdlAudioApi> {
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

pub(super) fn open_sdl_stream(sample_rate: u32, channels: u16, is_float: bool) -> *mut c_void {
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

pub(super) fn signal_win32_event(handle: isize) {
    if handle == 0 || handle == -1 {
        return;
    }
    if let Some(addr) = crate::kernel_sync::resolve("SetEvent") {
        let set_event: unsafe extern "win64" fn(isize) -> i32 =
            unsafe { std::mem::transmute(addr) };
        let _ = unsafe { set_event(handle) };
    }
}


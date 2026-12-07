use std::collections::{HashMap, VecDeque};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::Duration;

const SDL_INIT_VIDEO: u32 = 0x0000_0020;
const SDL_INIT_EVENTS: u32 = 0x0000_4000;
const MAX_MSG_QUEUE: usize = 4096;

#[allow(dead_code)]
const SDL_WINDOW_FULLSCREEN: u64 = 0x0000_0000_0000_0001;
const SDL_WINDOW_RESIZABLE: u64 = 0x0000_0000_0000_0020;
const SDL_WINDOW_VULKAN: u64 = 0x0000_0000_1000_0000;

const SDL_EVENT_QUIT: u32 = 0x100;
const SDL_EVENT_WINDOW_RESIZED: u32 = 0x206;
const SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED: u32 = 0x207;
const SDL_EVENT_WINDOW_FOCUS_GAINED: u32 = 0x20E;
const SDL_EVENT_WINDOW_FOCUS_LOST: u32 = 0x20F;
const SDL_EVENT_WINDOW_CLOSE_REQUESTED: u32 = 0x210;
const SDL_EVENT_KEY_DOWN: u32 = 0x300;
const SDL_EVENT_KEY_UP: u32 = 0x301;
const SDL_EVENT_MOUSE_MOTION: u32 = 0x400;
const SDL_EVENT_MOUSE_BUTTON_DOWN: u32 = 0x401;
const SDL_EVENT_MOUSE_BUTTON_UP: u32 = 0x402;
const SDL_EVENT_MOUSE_WHEEL: u32 = 0x403;

const WM_SIZE: u32 = 0x0005;
const WM_SETFOCUS: u32 = 0x0007;
const WM_KILLFOCUS: u32 = 0x0008;
const WM_CLOSE: u32 = 0x0010;
const WM_QUIT: u32 = 0x0012;
const WM_KEYDOWN: u32 = 0x0100;
const WM_KEYUP: u32 = 0x0101;
const WM_MOUSEMOVE: u32 = 0x0200;
const WM_LBUTTONDOWN: u32 = 0x0201;
const WM_LBUTTONUP: u32 = 0x0202;
const WM_RBUTTONDOWN: u32 = 0x0204;
const WM_RBUTTONUP: u32 = 0x0205;
const WM_MBUTTONDOWN: u32 = 0x0207;
const WM_MBUTTONUP: u32 = 0x0208;
const WM_MOUSEWHEEL: u32 = 0x020A;
const WM_XBUTTONDOWN: u32 = 0x020B;
const WM_XBUTTONUP: u32 = 0x020C;

const PM_REMOVE: u32 = 0x0001;
const SW_HIDE: i32 = 0;
const CW_USEDEFAULT: i32 = i32::MIN;

type WndProc = unsafe extern "win64" fn(usize, u32, usize, isize) -> isize;

#[repr(C)]
union SdlEvent {
    r#type: u32,
    window: SdlWindowEvent,
    key: SdlKeyboardEvent,
    motion: SdlMouseMotionEvent,
    button: SdlMouseButtonEvent,
    wheel: SdlMouseWheelEvent,
    gdevice: SdlGamepadDeviceEvent,
    padding: [u8; 128],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SdlWindowEvent {
    r#type: u32,
    reserved: u32,
    timestamp: u64,
    window_id: u32,
    data1: i32,
    data2: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SdlKeyboardEvent {
    r#type: u32,
    reserved: u32,
    timestamp: u64,
    window_id: u32,
    which: u32,
    scancode: u32,
    key: u32,
    r#mod: u16,
    raw: u16,
    down: bool,
    repeat: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SdlMouseMotionEvent {
    r#type: u32,
    reserved: u32,
    timestamp: u64,
    window_id: u32,
    which: u32,
    state: u32,
    x: f32,
    y: f32,
    xrel: f32,
    yrel: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SdlMouseButtonEvent {
    r#type: u32,
    reserved: u32,
    timestamp: u64,
    window_id: u32,
    which: u32,
    button: u8,
    down: bool,
    clicks: u8,
    padding: u8,
    x: f32,
    y: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SdlMouseWheelEvent {
    r#type: u32,
    reserved: u32,
    timestamp: u64,
    window_id: u32,
    which: u32,
    x: f32,
    y: f32,
    direction: u32,
    mouse_x: f32,
    mouse_y: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SdlGamepadDeviceEvent {
    r#type: u32,
    reserved: u32,
    timestamp: u64,
    which: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Msg {
    pub hwnd: usize,
    pub message: u32,
    pub _pad: u32,
    pub wparam: usize,
    pub lparam: isize,
    pub time: u32,
    pub pt: Point,
    pub _pad2: u32,
}

#[repr(C)]
struct WndClassExA {
    cb_size: u32,
    style: u32,
    lpfn_wnd_proc: Option<WndProc>,
    cb_cls_extra: i32,
    cb_wnd_extra: i32,
    h_instance: usize,
    h_icon: usize,
    h_cursor: usize,
    hbr_background: usize,
    lpsz_menu_name: *const c_char,
    lpsz_class_name: *const c_char,
    h_icon_sm: usize,
}

#[repr(C)]
struct WndClassExW {
    cb_size: u32,
    style: u32,
    lpfn_wnd_proc: Option<WndProc>,
    cb_cls_extra: i32,
    cb_wnd_extra: i32,
    h_instance: usize,
    h_icon: usize,
    h_cursor: usize,
    hbr_background: usize,
    lpsz_menu_name: *const u16,
    lpsz_class_name: *const u16,
    h_icon_sm: usize,
}

#[repr(C)]
struct MonitorInfo {
    cb_size: u32,
    rc_monitor: Rect,
    rc_work: Rect,
    dw_flags: u32,
}

#[derive(Clone, Copy, Default)]
pub struct GamepadSnapshot {
    pub axes: [i16; 6],
    pub buttons: u32,
}

struct Sdl3Api {
    set_hint: unsafe extern "C" fn(*const c_char, *const c_char) -> bool,
    init: unsafe extern "C" fn(u32) -> bool,
    create_window: unsafe extern "C" fn(*const c_char, c_int, c_int, u64) -> *mut c_void,
    destroy_window: unsafe extern "C" fn(*mut c_void),
    get_window_id: unsafe extern "C" fn(*mut c_void) -> u32,
    set_window_size: unsafe extern "C" fn(*mut c_void, c_int, c_int) -> bool,
    set_window_position: unsafe extern "C" fn(*mut c_void, c_int, c_int) -> bool,
    set_window_title: unsafe extern "C" fn(*mut c_void, *const c_char) -> bool,
    show_window: unsafe extern "C" fn(*mut c_void) -> bool,
    hide_window: unsafe extern "C" fn(*mut c_void) -> bool,
    set_window_fullscreen: unsafe extern "C" fn(*mut c_void, bool) -> bool,
    poll_event: unsafe extern "C" fn(*mut SdlEvent) -> bool,
    vulkan_get_instance_extensions: unsafe extern "C" fn(*mut u32) -> *const *const c_char,
    vulkan_create_surface:
        unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void, *mut u64) -> bool,
    show_cursor: unsafe extern "C" fn() -> bool,
    hide_cursor: unsafe extern "C" fn() -> bool,
    set_window_relative_mouse_mode: unsafe extern "C" fn(*mut c_void, bool) -> bool,
    set_joystick_events_enabled: Option<unsafe extern "C" fn(bool)>,
    set_gamepad_events_enabled: Option<unsafe extern "C" fn(bool)>,
}

unsafe impl Send for Sdl3Api {}
unsafe impl Sync for Sdl3Api {}

enum WsiCmd {
    CreateWindow {
        title: String,
        width: i32,
        height: i32,
        reply: SyncSender<(usize, u32)>,
    },
    DestroyWindow {
        sdl_window: usize,
    },
    CreateVulkanSurface {
        sdl_window: usize,
        vk_instance: usize,
        allocator: usize,
        reply: SyncSender<Option<u64>>,
    },
    GetVulkanExtensions {
        reply: SyncSender<Vec<String>>,
    },
    ShowWindow {
        sdl_window: usize,
        show: bool,
    },
    SetWindowPos {
        sdl_window: usize,
        pos: Option<(i32, i32)>,
        size: Option<(i32, i32)>,
    },
    SetWindowTitle {
        sdl_window: usize,
        title: String,
    },
    SetFullscreen {
        sdl_window: usize,
        fullscreen: bool,
        reply: SyncSender<bool>,
    },
    SetRelativeMouse {
        sdl_window: usize,
        enabled: bool,
        reply: SyncSender<bool>,
    },
    ShowCursor {
        show: bool,
    },
}

struct WsiActor {
    tx: Sender<WsiCmd>,
}

static SDL3: OnceLock<Option<Sdl3Api>> = OnceLock::new();
static WSI_ACTOR: OnceLock<Option<WsiActor>> = OnceLock::new();
static WSI_ACTOR_TID: AtomicU64 = AtomicU64::new(0);

fn load_sdl3() -> Option<&'static Sdl3Api> {
    SDL3.get_or_init(|| unsafe {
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
        Some(Sdl3Api {
            set_hint: sym!(
                "SDL_SetHint",
                unsafe extern "C" fn(*const c_char, *const c_char) -> bool
            ),
            init: sym!("SDL_InitSubSystem", unsafe extern "C" fn(u32) -> bool),
            create_window: sym!(
                "SDL_CreateWindow",
                unsafe extern "C" fn(*const c_char, c_int, c_int, u64) -> *mut c_void
            ),
            destroy_window: sym!("SDL_DestroyWindow", unsafe extern "C" fn(*mut c_void)),
            get_window_id: sym!("SDL_GetWindowID", unsafe extern "C" fn(*mut c_void) -> u32),
            set_window_size: sym!(
                "SDL_SetWindowSize",
                unsafe extern "C" fn(*mut c_void, c_int, c_int) -> bool
            ),
            set_window_position: sym!(
                "SDL_SetWindowPosition",
                unsafe extern "C" fn(*mut c_void, c_int, c_int) -> bool
            ),
            set_window_title: sym!(
                "SDL_SetWindowTitle",
                unsafe extern "C" fn(*mut c_void, *const c_char) -> bool
            ),
            show_window: sym!("SDL_ShowWindow", unsafe extern "C" fn(*mut c_void) -> bool),
            hide_window: sym!("SDL_HideWindow", unsafe extern "C" fn(*mut c_void) -> bool),
            set_window_fullscreen: sym!(
                "SDL_SetWindowFullscreen",
                unsafe extern "C" fn(*mut c_void, bool) -> bool
            ),
            poll_event: sym!("SDL_PollEvent", unsafe extern "C" fn(*mut SdlEvent) -> bool),
            vulkan_get_instance_extensions: sym!(
                "SDL_Vulkan_GetInstanceExtensions",
                unsafe extern "C" fn(*mut u32) -> *const *const c_char
            ),
            vulkan_create_surface: sym!(
                "SDL_Vulkan_CreateSurface",
                unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void, *mut u64) -> bool
            ),
            show_cursor: sym!("SDL_ShowCursor", unsafe extern "C" fn() -> bool),
            hide_cursor: sym!("SDL_HideCursor", unsafe extern "C" fn() -> bool),
            set_window_relative_mouse_mode: sym!(
                "SDL_SetWindowRelativeMouseMode",
                unsafe extern "C" fn(*mut c_void, bool) -> bool
            ),
            set_joystick_events_enabled: {
                let p = libc::dlsym(handle, c"SDL_SetJoystickEventsEnabled".as_ptr());
                (!p.is_null()).then(|| std::mem::transmute(p))
            },
            set_gamepad_events_enabled: {
                let p = libc::dlsym(handle, c"SDL_SetGamepadEventsEnabled".as_ptr());
                (!p.is_null()).then(|| std::mem::transmute(p))
            },
        })
    })
    .as_ref()
}

fn current_tid() -> u64 {
    unsafe { libc::syscall(libc::SYS_gettid) as u64 }
}

fn is_wsi_actor_thread() -> bool {
    let tid = WSI_ACTOR_TID.load(Ordering::Acquire);
    tid != 0 && tid == current_tid()
}

fn ensure_wsi_actor() -> Option<&'static WsiActor> {
    WSI_ACTOR
        .get_or_init(|| {
            let has_display = std::env::var_os("WAYLAND_DISPLAY").is_some()
                || std::env::var_os("WAYLAND_SOCKET").is_some()
                || std::env::var_os("DISPLAY").is_some();
            if !has_display {
                return None;
            }
            let api = load_sdl3()?;
            let (tx, rx) = mpsc::channel::<WsiCmd>();
            let (ready_tx, ready_rx) = mpsc::sync_channel::<bool>(1);
            std::thread::Builder::new()
                .name("wsi-sdl3".to_owned())
                .spawn(move || {
                    unsafe {
                        (api.set_hint)(c"SDL_NO_SIGNAL_HANDLERS".as_ptr(), c"1".as_ptr());
                        if let Some(f) = api.set_joystick_events_enabled {
                            f(false);
                        }
                        if let Some(f) = api.set_gamepad_events_enabled {
                            f(false);
                        }
                        if !(api.init)(SDL_INIT_VIDEO | SDL_INIT_EVENTS) {
                            let _ = ready_tx.send(false);
                            return;
                        }
                    }
                    WSI_ACTOR_TID.store(current_tid(), Ordering::Release);
                    let _ = ready_tx.send(true);
                    wsi_actor_loop(api, rx);
                })
                .ok()?;
            ready_rx.recv().ok().filter(|&ok| ok).map(|_| WsiActor { tx })
        })
        .as_ref()
}

fn wsi_actor_loop(api: &'static Sdl3Api, rx: mpsc::Receiver<WsiCmd>) {
    loop {
        match rx.recv_timeout(Duration::from_millis(4)) {
            Ok(cmd) => {
                handle_wsi_cmd(api, cmd);
                while let Ok(next) = rx.try_recv() {
                    handle_wsi_cmd(api, next);
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        pump_sdl_events_on_actor(api);
    }
}

fn handle_wsi_cmd(api: &Sdl3Api, cmd: WsiCmd) {
    match cmd {
        WsiCmd::CreateWindow {
            title,
            width,
            height,
            reply,
        } => {
            let c_title =
                CString::new(title.as_str()).unwrap_or_else(|_| CString::new("LARP").unwrap());
            let ptr = unsafe {
                (api.create_window)(
                    c_title.as_ptr(),
                    width as c_int,
                    height as c_int,
                    SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE,
                )
            };
            let res = if ptr.is_null() {
                (0, 0)
            } else {
                (ptr as usize, unsafe { (api.get_window_id)(ptr) })
            };
            let _ = reply.send(res);
        }
        WsiCmd::DestroyWindow { sdl_window } => {
            if sdl_window != 0 {
                unsafe { (api.destroy_window)(sdl_window as *mut c_void) };
            }
        }
        WsiCmd::CreateVulkanSurface {
            sdl_window,
            vk_instance,
            allocator,
            reply,
        } => {
            let mut surface = 0u64;
            let ok = unsafe {
                (api.vulkan_create_surface)(
                    sdl_window as *mut c_void,
                    vk_instance as *mut c_void,
                    allocator as *const c_void,
                    &mut surface,
                )
            };
            let _ = reply.send(ok.then_some(surface));
        }
        WsiCmd::GetVulkanExtensions { reply } => {
            let mut count: u32 = 0;
            let ptrs = unsafe { (api.vulkan_get_instance_extensions)(&mut count) };
            let mut out = Vec::new();
            if !ptrs.is_null() && count > 0 {
                out.reserve(count as usize);
                for i in 0..count as usize {
                    let s = unsafe { *ptrs.add(i) };
                    if !s.is_null()
                        && let Ok(name) = unsafe { CStr::from_ptr(s) }.to_str()
                    {
                        out.push(name.to_owned());
                    }
                }
            }
            let _ = reply.send(out);
        }
        WsiCmd::ShowWindow { sdl_window, show } => {
            if sdl_window != 0 {
                if show {
                    unsafe { (api.show_window)(sdl_window as *mut c_void) };
                } else {
                    unsafe { (api.hide_window)(sdl_window as *mut c_void) };
                }
            }
        }
        WsiCmd::SetWindowPos {
            sdl_window,
            pos,
            size,
        } => {
            if sdl_window != 0 {
                if let Some((x, y)) = pos {
                    unsafe { (api.set_window_position)(sdl_window as *mut c_void, x, y) };
                }
                if let Some((w, h)) = size {
                    unsafe { (api.set_window_size)(sdl_window as *mut c_void, w, h) };
                }
            }
        }
        WsiCmd::SetWindowTitle { sdl_window, title } => {
            if sdl_window != 0
                && let Ok(c) = CString::new(title)
            {
                unsafe { (api.set_window_title)(sdl_window as *mut c_void, c.as_ptr()) };
            }
        }
        WsiCmd::SetFullscreen {
            sdl_window,
            fullscreen,
            reply,
        } => {
            let ok = sdl_window != 0
                && unsafe { (api.set_window_fullscreen)(sdl_window as *mut c_void, fullscreen) };
            let _ = reply.send(ok);
        }
        WsiCmd::SetRelativeMouse {
            sdl_window,
            enabled,
            reply,
        } => {
            let ok = sdl_window != 0
                && unsafe {
                    (api.set_window_relative_mouse_mode)(sdl_window as *mut c_void, enabled)
                };
            let _ = reply.send(ok);
        }
        WsiCmd::ShowCursor { show } => {
            if show {
                unsafe { (api.show_cursor)() };
            } else {
                unsafe { (api.hide_cursor)() };
            }
        }
    }
}

struct WindowRecord {
    sdl_window: usize,
    sdl_id: u32,
    wndproc: Option<WndProc>,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    style: u32,
    ex_style: u32,
    user_data: isize,
    visible: bool,
    fullscreen: bool,
    title: String,
    props: HashMap<String, usize>,
}

struct WsiState {
    classes: HashMap<String, Option<WndProc>>,
    windows: HashMap<usize, WindowRecord>,
    sdl_to_hwnd: HashMap<u32, usize>,
    messages: VecDeque<Msg>,
    active_hwnd: usize,
    mouse_x: f32,
    mouse_y: f32,
    mouse_dx: f32,
    mouse_dy: f32,
    mouse_wheel: f32,
    mouse_buttons: u32,
    click_capture_hwnd: usize,
    focus_lost: bool,
    f10_pressed: bool,
    quit_posted: bool,
    quit_code: i32,
}

impl WsiState {
    fn push_msg(&mut self, msg: Msg) {
        if msg.message == WM_MOUSEMOVE
            && let Some(back) = self.messages.back_mut()
            && back.message == WM_MOUSEMOVE
            && back.hwnd == msg.hwnd
        {
            *back = msg;
            return;
        }
        if self.messages.len() >= MAX_MSG_QUEUE {
            self.messages.pop_front();
        }
        self.messages.push_back(msg);
    }
}

static WSI: LazyLock<Mutex<WsiState>> = LazyLock::new(|| {
    Mutex::new(WsiState {
        classes: HashMap::new(),
        windows: HashMap::new(),
        sdl_to_hwnd: HashMap::new(),
        messages: VecDeque::new(),
        active_hwnd: 0,
        mouse_x: 0.0,
        mouse_y: 0.0,
        mouse_dx: 0.0,
        mouse_dy: 0.0,
        mouse_wheel: 0.0,
        mouse_buttons: 0,
        click_capture_hwnd: 0,
        focus_lost: false,
        f10_pressed: false,
        quit_posted: false,
        quit_code: 0,
    })
});

static NEXT_HWND: AtomicUsize = AtomicUsize::new(0x0001_0000);
static NEXT_ATOM: AtomicU32 = AtomicU32::new(0xC000);
static CURSOR_SHOW_COUNT: AtomicI32 = AtomicI32::new(0);
static KEY_STATE: [AtomicBool; 256] = [const { AtomicBool::new(false) }; 256];

pub fn window_sdl_ptr(hwnd: usize) -> Option<*mut c_void> {
    let st = WSI.lock().ok()?;
    let ptr = st.windows.get(&hwnd)?.sdl_window;
    if ptr == 0 {
        None
    } else {
        Some(ptr as *mut c_void)
    }
}

pub fn sdl_window_for_hwnd(hwnd: usize) -> Option<*mut c_void> {
    window_sdl_ptr(hwnd)
}

pub fn sdl_vulkan_get_instance_extensions() -> Vec<String> {
    let Some(actor) = ensure_wsi_actor() else {
        return Vec::new();
    };
    let (tx, rx) = mpsc::sync_channel(1);
    if actor
        .tx
        .send(WsiCmd::GetVulkanExtensions { reply: tx })
        .is_err()
    {
        return Vec::new();
    }
    rx.recv().unwrap_or_default()
}

pub fn sdl_vulkan_create_surface(
    hwnd: usize,
    vk_instance: *mut c_void,
    allocator: *const c_void,
    out_surface: *mut u64,
) -> bool {
    let Some(actor) = ensure_wsi_actor() else {
        return false;
    };
    let Some(win) = window_sdl_ptr(hwnd) else {
        return false;
    };
    if out_surface.is_null() {
        return false;
    }
    let (tx, rx) = mpsc::sync_channel(1);
    if actor
        .tx
        .send(WsiCmd::CreateVulkanSurface {
            sdl_window: win as usize,
            vk_instance: vk_instance as usize,
            allocator: allocator as usize,
            reply: tx,
        })
        .is_err()
    {
        return false;
    }
    if let Ok(Some(surface)) = rx.recv() {
        unsafe { *out_surface = surface };
        true
    } else {
        false
    }
}

pub fn create_vulkan_surface(hwnd: usize, vk_instance: u64) -> Option<u64> {
    let mut surface = 0u64;
    if sdl_vulkan_create_surface(hwnd, vk_instance as *mut c_void, ptr::null(), &mut surface) {
        Some(surface)
    } else {
        None
    }
}

pub fn set_relative_mouse_mode(hwnd: usize, enabled: bool) -> bool {
    let Some(actor) = ensure_wsi_actor() else {
        return false;
    };
    let target_hwnd = if hwnd != 0 {
        hwnd
    } else {
        WSI.lock().ok().map(|st| st.active_hwnd).unwrap_or(0)
    };
    let Some(win) = window_sdl_ptr(target_hwnd) else {
        return false;
    };
    let (tx, rx) = mpsc::sync_channel(1);
    if actor
        .tx
        .send(WsiCmd::SetRelativeMouse {
            sdl_window: win as usize,
            enabled,
            reply: tx,
        })
        .is_err()
    {
        return false;
    }
    rx.recv().unwrap_or(false)
}

pub fn gamepad_snapshot() -> Option<GamepadSnapshot> {
    None
}

pub fn take_mouse_events() -> (usize, usize, bool, bool, f32) {
    if let Ok(mut st) = WSI.lock() {
        let clicked = std::mem::take(&mut st.click_capture_hwnd);
        let focus_lost = std::mem::take(&mut st.focus_lost);
        let f10 = std::mem::take(&mut st.f10_pressed);
        let wheel = std::mem::take(&mut st.mouse_wheel);
        (clicked, st.active_hwnd, focus_lost, f10, wheel)
    } else {
        (0, 0, false, false, 0.0)
    }
}

pub fn mouse_snapshot() -> (f32, f32, f32, f32, u32) {
    if let Ok(mut st) = WSI.lock() {
        let res = (
            st.mouse_x,
            st.mouse_y,
            st.mouse_dx,
            st.mouse_dy,
            st.mouse_buttons,
        );
        st.mouse_dx = 0.0;
        st.mouse_dy = 0.0;
        res
    } else {
        (0.0, 0.0, 0.0, 0.0, 0)
    }
}

fn read_cstr(ptr: *const c_char) -> String {
    if ptr.is_null() || (ptr as usize) < 0x10000 {
        return format!("#{}", ptr as usize);
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

fn read_wstr(ptr: *const u16) -> String {
    if ptr.is_null() || (ptr as usize) < 0x10000 {
        return format!("#{}", ptr as usize);
    }
    let mut len = 0usize;
    while unsafe { *ptr.add(len) } != 0 {
        len += 1;
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    String::from_utf16_lossy(slice)
}

fn sdl_scancode_to_vk(scancode: u32) -> u8 {
    match scancode {
        4..=29 => b'A' + (scancode - 4) as u8,
        30..=38 => b'1' + (scancode - 30) as u8,
        39 => b'0',
        40 => 0x0D,
        41 => 0x1B,
        42 => 0x08,
        43 => 0x09,
        44 => 0x20,
        58..=69 => 0x70 + (scancode - 58) as u8,
        79 => 0x27,
        80 => 0x25,
        81 => 0x28,
        82 => 0x26,
        224 => 0xA2,
        225 => 0xA0,
        226 => 0xA4,
        228 => 0xA3,
        229 => 0xA1,
        230 => 0xA5,
        _ => 0,
    }
}

fn vk_to_sdl_scancode(vk: u32) -> u32 {
    match vk {
        0x41..=0x5A => 4 + (vk - 0x41),
        0x31..=0x39 => 30 + (vk - 0x31),
        0x30 => 39,
        0x0D => 40,
        0x1B => 41,
        0x08 => 42,
        0x09 => 43,
        0x20 => 44,
        0x70..=0x7B => 58 + (vk - 0x70),
        0x27 => 79,
        0x25 => 80,
        0x28 => 81,
        0x26 => 82,
        0x10 | 0xA0 => 225,
        0xA1 => 229,
        0x11 | 0xA2 => 224,
        0xA3 => 228,
        0x12 | 0xA4 => 226,
        0xA5 => 230,
        _ => 0,
    }
}

pub fn pump_events() {
    let _ = ensure_wsi_actor();
}

fn win32_mouse_wparam(sdl_buttons: u32) -> usize {
    let mut flags = 0usize;
    if (sdl_buttons & (1 << 0)) != 0 {
        flags |= 0x0001;
    }
    if (sdl_buttons & (1 << 2)) != 0 {
        flags |= 0x0002;
    }
    if (sdl_buttons & (1 << 1)) != 0 {
        flags |= 0x0010;
    }
    if (sdl_buttons & (1 << 3)) != 0 {
        flags |= 0x0020;
    }
    if (sdl_buttons & (1 << 4)) != 0 {
        flags |= 0x0040;
    }
    flags
}

fn pump_sdl_events_on_actor(api: &Sdl3Api) {
    let mut ev = SdlEvent { padding: [0; 128] };
    while unsafe { (api.poll_event)(&mut ev) } {
        let kind = unsafe { ev.r#type };
        match kind {
            SDL_EVENT_QUIT => {
                let mut exit_host = false;
                if let Ok(mut st) = WSI.lock() {
                    let hwnd = st.active_hwnd;
                    exit_host = st.windows.get(&hwnd).is_some_and(|w| w.wndproc.is_none());
                    st.quit_posted = true;
                    st.push_msg(Msg {
                        hwnd,
                        message: WM_QUIT,
                        ..Default::default()
                    });
                }
                if exit_host {
                    std::process::exit(0);
                }
            }
            SDL_EVENT_WINDOW_CLOSE_REQUESTED => {
                let wev = unsafe { ev.window };
                let mut exit_host = false;
                if let Ok(mut st) = WSI.lock() {
                    let hwnd = st
                        .sdl_to_hwnd
                        .get(&wev.window_id)
                        .copied()
                        .unwrap_or(st.active_hwnd);
                    exit_host = st.windows.get(&hwnd).is_some_and(|w| w.wndproc.is_none());
                    st.push_msg(Msg {
                        hwnd,
                        message: WM_CLOSE,
                        ..Default::default()
                    });
                }
                if exit_host {
                    std::process::exit(0);
                }
            }
            SDL_EVENT_WINDOW_RESIZED | SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED => {
                let wev = unsafe { ev.window };
                if let Ok(mut st) = WSI.lock() {
                    if let Some(&hwnd) = st.sdl_to_hwnd.get(&wev.window_id) {
                        if let Some(rec) = st.windows.get_mut(&hwnd) {
                            rec.width = wev.data1.max(1);
                            rec.height = wev.data2.max(1);
                        }
                        let lparam =
                            ((wev.data2 as usize & 0xFFFF) << 16) | (wev.data1 as usize & 0xFFFF);
                        st.push_msg(Msg {
                            hwnd,
                            message: WM_SIZE,
                            lparam: lparam as isize,
                            ..Default::default()
                        });
                    }
                }
            }
            SDL_EVENT_WINDOW_FOCUS_GAINED => {
                let wev = unsafe { ev.window };
                if let Ok(mut st) = WSI.lock() {
                    if let Some(&hwnd) = st.sdl_to_hwnd.get(&wev.window_id) {
                        st.active_hwnd = hwnd;
                        st.push_msg(Msg {
                            hwnd,
                            message: WM_SETFOCUS,
                            ..Default::default()
                        });
                    }
                }
            }
            SDL_EVENT_WINDOW_FOCUS_LOST => {
                let wev = unsafe { ev.window };
                if let Ok(mut st) = WSI.lock() {
                    st.focus_lost = true;
                    if let Some(&hwnd) = st.sdl_to_hwnd.get(&wev.window_id) {
                        st.push_msg(Msg {
                            hwnd,
                            message: WM_KILLFOCUS,
                            ..Default::default()
                        });
                    }
                }
            }
            SDL_EVENT_KEY_DOWN | SDL_EVENT_KEY_UP => {
                let kev = unsafe { ev.key };
                let down = kind == SDL_EVENT_KEY_DOWN;
                let vk = sdl_scancode_to_vk(kev.scancode);
                if vk != 0 {
                    KEY_STATE[vk as usize].store(down, Ordering::Relaxed);
                    if vk == 0xA0 || vk == 0xA1 {
                        KEY_STATE[0x10].store(down, Ordering::Relaxed);
                    } else if vk == 0xA2 || vk == 0xA3 {
                        KEY_STATE[0x11].store(down, Ordering::Relaxed);
                    } else if vk == 0xA4 || vk == 0xA5 {
                        KEY_STATE[0x12].store(down, Ordering::Relaxed);
                    }
                    if down && vk == 0x79 {
                        if let Ok(mut st) = WSI.lock() {
                            st.f10_pressed = true;
                        }
                    }
                    if down
                        && (vk == 0x7A
                            || (vk == 0x0D && KEY_STATE[0x12].load(Ordering::Relaxed)))
                    {
                        let hwnd = WSI.lock().ok().and_then(|st| {
                            st.sdl_to_hwnd
                                .get(&kev.window_id)
                                .copied()
                                .or(Some(st.active_hwnd))
                        });
                        if let Some(hwnd) = hwnd {
                            let _ = toggle_fullscreen_on_actor(api, hwnd);
                        }
                    }
                }
                if let Ok(mut st) = WSI.lock() {
                    let hwnd = st
                        .sdl_to_hwnd
                        .get(&kev.window_id)
                        .copied()
                        .unwrap_or(st.active_hwnd);
                    st.push_msg(Msg {
                        hwnd,
                        message: if down { WM_KEYDOWN } else { WM_KEYUP },
                        wparam: vk as usize,
                        ..Default::default()
                    });
                }
            }
            SDL_EVENT_MOUSE_MOTION => {
                let mev = unsafe { ev.motion };
                if let Ok(mut st) = WSI.lock() {
                    st.mouse_x = mev.x;
                    st.mouse_y = mev.y;
                    st.mouse_dx += mev.xrel;
                    st.mouse_dy += mev.yrel;
                    st.mouse_buttons = mev.state;
                    let hwnd = st
                        .sdl_to_hwnd
                        .get(&mev.window_id)
                        .copied()
                        .unwrap_or(st.active_hwnd);
                    let lparam = (((mev.y as i32 as usize) & 0xFFFF) << 16)
                        | ((mev.x as i32 as usize) & 0xFFFF);
                    st.push_msg(Msg {
                        hwnd,
                        message: WM_MOUSEMOVE,
                        lparam: lparam as isize,
                        pt: Point {
                            x: mev.x as i32,
                            y: mev.y as i32,
                        },
                        ..Default::default()
                    });
                }
            }
            SDL_EVENT_MOUSE_BUTTON_DOWN | SDL_EVENT_MOUSE_BUTTON_UP => {
                let bev = unsafe { ev.button };
                let down = kind == SDL_EVENT_MOUSE_BUTTON_DOWN;
                let (vk, msg_id, xbtn_hi) = match bev.button {
                    1 => (0x01u8, if down { WM_LBUTTONDOWN } else { WM_LBUTTONUP }, 0usize),
                    2 => (0x04u8, if down { WM_MBUTTONDOWN } else { WM_MBUTTONUP }, 0usize),
                    3 => (0x02u8, if down { WM_RBUTTONDOWN } else { WM_RBUTTONUP }, 0usize),
                    4 => (0x05u8, if down { WM_XBUTTONDOWN } else { WM_XBUTTONUP }, 1usize << 16),
                    5 => (0x06u8, if down { WM_XBUTTONDOWN } else { WM_XBUTTONUP }, 2usize << 16),
                    _ => (0, 0, 0),
                };
                if vk != 0 {
                    KEY_STATE[vk as usize].store(down, Ordering::Relaxed);
                }
                if let Ok(mut st) = WSI.lock() {
                    let bit = 1u32 << bev.button.saturating_sub(1);
                    if down {
                        st.mouse_buttons |= bit;
                    } else {
                        st.mouse_buttons &= !bit;
                    }
                    let hwnd = st
                        .sdl_to_hwnd
                        .get(&bev.window_id)
                        .copied()
                        .unwrap_or(st.active_hwnd);
                    if down && bev.button == 1 && hwnd != 0 {
                        st.click_capture_hwnd = hwnd;
                    }
                    if msg_id != 0 {
                        let lparam = (((bev.y as i32 as usize) & 0xFFFF) << 16)
                            | ((bev.x as i32 as usize) & 0xFFFF);
                        let wparam = xbtn_hi | win32_mouse_wparam(st.mouse_buttons);
                        st.push_msg(Msg {
                            hwnd,
                            message: msg_id,
                            wparam,
                            lparam: lparam as isize,
                            pt: Point {
                                x: bev.x as i32,
                                y: bev.y as i32,
                            },
                            ..Default::default()
                        });
                    }
                }
            }
            SDL_EVENT_MOUSE_WHEEL => {
                let wev = unsafe { ev.wheel };
                if let Ok(mut st) = WSI.lock() {
                    st.mouse_wheel += wev.y;
                    let hwnd = st
                        .sdl_to_hwnd
                        .get(&wev.window_id)
                        .copied()
                        .unwrap_or(st.active_hwnd);
                    let delta = (wev.y * 120.0).round().clamp(i16::MIN as f32, i16::MAX as f32)
                        as i16 as u16;
                    let wparam = ((delta as usize) << 16) | win32_mouse_wparam(st.mouse_buttons);
                    let lparam = (((wev.mouse_y as i32 as usize) & 0xFFFF) << 16)
                        | ((wev.mouse_x as i32 as usize) & 0xFFFF);
                    st.push_msg(Msg {
                        hwnd,
                        message: WM_MOUSEWHEEL,
                        wparam,
                        lparam: lparam as isize,
                        pt: Point {
                            x: wev.mouse_x as i32,
                            y: wev.mouse_y as i32,
                        },
                        ..Default::default()
                    });
                }
            }
            _ => {}
        }
    }
}

fn create_window_common(
    ex_style: u32,
    class_name: String,
    title: String,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
) -> usize {
    let w = if width <= 0 || width == CW_USEDEFAULT {
        1920
    } else {
        width
    };
    let h = if height <= 0 || height == CW_USEDEFAULT {
        1080
    } else {
        height
    };
    let pos_x = if x == CW_USEDEFAULT { 0 } else { x };
    let pos_y = if y == CW_USEDEFAULT { 0 } else { y };

    let mut sdl_window = 0usize;
    let mut sdl_id = 0u32;
    if let Some(actor) = ensure_wsi_actor() {
        let (tx, rx) = mpsc::sync_channel(1);
        if actor
            .tx
            .send(WsiCmd::CreateWindow {
                title: title.clone(),
                width: w,
                height: h,
                reply: tx,
            })
            .is_ok()
            && let Ok((win, id)) = rx.recv()
        {
            sdl_window = win;
            sdl_id = id;
        }
    }

    let hwnd = NEXT_HWND.fetch_add(4, Ordering::Relaxed);
    if let Ok(mut st) = WSI.lock() {
        let wndproc = st
            .classes
            .get(&class_name.to_ascii_lowercase())
            .copied()
            .flatten();
        if sdl_id != 0 {
            st.sdl_to_hwnd.insert(sdl_id, hwnd);
        }
        st.windows.insert(
            hwnd,
            WindowRecord {
                sdl_window,
                sdl_id,
                wndproc,
                x: pos_x,
                y: pos_y,
                width: w,
                height: h,
                style,
                ex_style,
                user_data: 0,
                visible: true,
                fullscreen: false,
                title,
                props: HashMap::new(),
            },
        );
        st.active_hwnd = hwnd;
    }
    pump_events();
    hwnd
}

unsafe extern "win64" fn register_class_ex_a(wc: *const WndClassExA) -> u16 {
    if wc.is_null() {
        return 0;
    }
    let class_name = read_cstr(unsafe { (*wc).lpsz_class_name }).to_ascii_lowercase();
    let wndproc = unsafe { (*wc).lpfn_wnd_proc };
    if let Ok(mut st) = WSI.lock() {
        st.classes.insert(class_name, wndproc);
    }
    NEXT_ATOM.fetch_add(1, Ordering::Relaxed) as u16
}

unsafe extern "win64" fn register_class_ex_w(wc: *const WndClassExW) -> u16 {
    if wc.is_null() {
        return 0;
    }
    let class_name = read_wstr(unsafe { (*wc).lpsz_class_name }).to_ascii_lowercase();
    let wndproc = unsafe { (*wc).lpfn_wnd_proc };
    if let Ok(mut st) = WSI.lock() {
        st.classes.insert(class_name, wndproc);
    }
    NEXT_ATOM.fetch_add(1, Ordering::Relaxed) as u16
}

unsafe extern "win64" fn unregister_class_a(_name: *const c_char, _inst: usize) -> i32 {
    1
}

unsafe extern "win64" fn unregister_class_w(_name: *const u16, _inst: usize) -> i32 {
    1
}

unsafe extern "win64" fn create_window_ex_a(
    ex_style: u32,
    class_name: *const c_char,
    window_name: *const c_char,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    _parent: usize,
    _menu: usize,
    _instance: usize,
    _param: *mut c_void,
) -> usize {
    create_window_common(
        ex_style,
        read_cstr(class_name),
        read_cstr(window_name),
        style,
        x,
        y,
        width,
        height,
    )
}

unsafe extern "win64" fn create_window_ex_w(
    ex_style: u32,
    class_name: *const u16,
    window_name: *const u16,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    _parent: usize,
    _menu: usize,
    _instance: usize,
    _param: *mut c_void,
) -> usize {
    create_window_common(
        ex_style,
        read_wstr(class_name),
        read_wstr(window_name),
        style,
        x,
        y,
        width,
        height,
    )
}

unsafe extern "win64" fn destroy_window(hwnd: usize) -> i32 {
    let mut sdl_ptr = 0usize;
    if let Ok(mut st) = WSI.lock() {
        if let Some(rec) = st.windows.remove(&hwnd) {
            sdl_ptr = rec.sdl_window;
            if rec.sdl_id != 0 {
                st.sdl_to_hwnd.remove(&rec.sdl_id);
            }
            if st.active_hwnd == hwnd {
                st.active_hwnd = st.windows.keys().next().copied().unwrap_or(0);
            }
        }
    }
    if sdl_ptr != 0
        && let Some(actor) = ensure_wsi_actor()
    {
        let _ = actor.tx.send(WsiCmd::DestroyWindow {
            sdl_window: sdl_ptr,
        });
    }
    1
}

unsafe extern "win64" fn show_window(hwnd: usize, cmd_show: i32) -> i32 {
    let mut sdl_ptr = 0usize;
    let mut was_visible = false;
    if let Ok(mut st) = WSI.lock() {
        if let Some(rec) = st.windows.get_mut(&hwnd) {
            was_visible = rec.visible;
            rec.visible = cmd_show != SW_HIDE;
            sdl_ptr = rec.sdl_window;
        }
    }
    if sdl_ptr != 0
        && let Some(actor) = ensure_wsi_actor()
    {
        let _ = actor.tx.send(WsiCmd::ShowWindow {
            sdl_window: sdl_ptr,
            show: cmd_show != SW_HIDE,
        });
    }
    i32::from(was_visible)
}

unsafe extern "win64" fn update_window(_hwnd: usize) -> i32 {
    1
}

unsafe extern "win64" fn is_window(hwnd: usize) -> i32 {
    WSI.lock()
        .map(|st| i32::from(st.windows.contains_key(&hwnd)))
        .unwrap_or(0)
}

unsafe extern "win64" fn is_window_visible(hwnd: usize) -> i32 {
    WSI.lock()
        .map(|st| i32::from(st.windows.get(&hwnd).is_some_and(|w| w.visible)))
        .unwrap_or(0)
}

unsafe extern "win64" fn get_client_rect(hwnd: usize, rect: *mut Rect) -> i32 {
    if rect.is_null() {
        return 0;
    }
    let (w, h) = WSI
        .lock()
        .ok()
        .and_then(|st| st.windows.get(&hwnd).map(|r| (r.width, r.height)))
        .unwrap_or((1920, 1080));
    unsafe {
        *rect = Rect {
            left: 0,
            top: 0,
            right: w,
            bottom: h,
        };
    }
    1
}

unsafe extern "win64" fn get_window_rect(hwnd: usize, rect: *mut Rect) -> i32 {
    if rect.is_null() {
        return 0;
    }
    let (x, y, w, h) = WSI
        .lock()
        .ok()
        .and_then(|st| st.windows.get(&hwnd).map(|r| (r.x, r.y, r.width, r.height)))
        .unwrap_or((0, 0, 1920, 1080));
    unsafe {
        *rect = Rect {
            left: x,
            top: y,
            right: x + w,
            bottom: y + h,
        };
    }
    1
}

unsafe extern "win64" fn set_window_pos(
    hwnd: usize,
    _insert_after: usize,
    x: i32,
    y: i32,
    cx: i32,
    cy: i32,
    flags: u32,
) -> i32 {
    let mut sdl_ptr = 0usize;
    let move_ok = (flags & 0x0002) == 0;
    let size_ok = (flags & 0x0001) == 0;
    if let Ok(mut st) = WSI.lock() {
        if let Some(rec) = st.windows.get_mut(&hwnd) {
            if move_ok {
                rec.x = x;
                rec.y = y;
            }
            if size_ok && cx > 0 && cy > 0 {
                rec.width = cx;
                rec.height = cy;
            }
            sdl_ptr = rec.sdl_window;
        }
    }
    if sdl_ptr != 0
        && let Some(actor) = ensure_wsi_actor()
    {
        let _ = actor.tx.send(WsiCmd::SetWindowPos {
            sdl_window: sdl_ptr,
            pos: move_ok.then_some((x, y)),
            size: (size_ok && cx > 0 && cy > 0).then_some((cx, cy)),
        });
    }
    1
}

unsafe extern "win64" fn move_window(
    hwnd: usize,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    _repaint: i32,
) -> i32 {
    unsafe { set_window_pos(hwnd, 0, x, y, width, height, 0) }
}

unsafe extern "win64" fn adjust_window_rect(_rect: *mut Rect, _style: u32, _menu: i32) -> i32 {
    1
}

unsafe extern "win64" fn adjust_window_rect_ex(
    _rect: *mut Rect,
    _style: u32,
    _menu: i32,
    _ex_style: u32,
) -> i32 {
    1
}

unsafe extern "win64" fn client_to_screen(_hwnd: usize, _pt: *mut Point) -> i32 {
    1
}

unsafe extern "win64" fn screen_to_client(_hwnd: usize, _pt: *mut Point) -> i32 {
    1
}

unsafe extern "win64" fn set_window_text_a(hwnd: usize, text: *const c_char) -> i32 {
    let title = read_cstr(text);
    let mut sdl_ptr = 0usize;
    if let Ok(mut st) = WSI.lock() {
        if let Some(rec) = st.windows.get_mut(&hwnd) {
            rec.title = title.clone();
            sdl_ptr = rec.sdl_window;
        }
    }
    if sdl_ptr != 0
        && let Some(actor) = ensure_wsi_actor()
    {
        let _ = actor.tx.send(WsiCmd::SetWindowTitle {
            sdl_window: sdl_ptr,
            title,
        });
    }
    1
}

unsafe extern "win64" fn set_window_text_w(hwnd: usize, text: *const u16) -> i32 {
    let title = read_wstr(text);
    let mut sdl_ptr = 0usize;
    if let Ok(mut st) = WSI.lock() {
        if let Some(rec) = st.windows.get_mut(&hwnd) {
            rec.title = title.clone();
            sdl_ptr = rec.sdl_window;
        }
    }
    if sdl_ptr != 0
        && let Some(actor) = ensure_wsi_actor()
    {
        let _ = actor.tx.send(WsiCmd::SetWindowTitle {
            sdl_window: sdl_ptr,
            title,
        });
    }
    1
}

unsafe extern "win64" fn get_window_text_w(hwnd: usize, buf: *mut u16, max_count: i32) -> i32 {
    if buf.is_null() || max_count <= 0 {
        return 0;
    }
    let title = WSI
        .lock()
        .ok()
        .and_then(|st| st.windows.get(&hwnd).map(|r| r.title.clone()))
        .unwrap_or_default();
    let utf16: Vec<u16> = title.encode_utf16().collect();
    let n = utf16.len().min((max_count - 1) as usize);
    unsafe {
        ptr::copy_nonoverlapping(utf16.as_ptr(), buf, n);
        *buf.add(n) = 0;
    }
    n as i32
}

unsafe extern "win64" fn get_window_text_a(hwnd: usize, buf: *mut c_char, max_count: i32) -> i32 {
    if buf.is_null() || max_count <= 0 {
        return 0;
    }
    let title = WSI
        .lock()
        .ok()
        .and_then(|st| st.windows.get(&hwnd).map(|r| r.title.clone()))
        .unwrap_or_default();
    let bytes = title.as_bytes();
    let n = bytes.len().min((max_count - 1) as usize);
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr().cast(), buf, n);
        *buf.add(n) = 0;
    }
    n as i32
}

unsafe extern "win64" fn get_window_text_length_w(hwnd: usize) -> i32 {
    WSI.lock()
        .ok()
        .and_then(|st| {
            st.windows
                .get(&hwnd)
                .map(|r| r.title.encode_utf16().count() as i32)
        })
        .unwrap_or(0)
}

unsafe extern "win64" fn get_window_long_ptr_w(hwnd: usize, index: i32) -> isize {
    let Ok(st) = WSI.lock() else { return 0 };
    let Some(rec) = st.windows.get(&hwnd) else {
        return 0;
    };
    match index {
        -4 => rec.wndproc.map_or(0, |f| f as usize as isize),
        -16 => rec.style as isize,
        -20 => rec.ex_style as isize,
        -21 => rec.user_data,
        _ => 0,
    }
}

unsafe extern "win64" fn set_window_long_ptr_w(hwnd: usize, index: i32, new_val: isize) -> isize {
    let Ok(mut st) = WSI.lock() else { return 0 };
    let Some(rec) = st.windows.get_mut(&hwnd) else {
        return 0;
    };
    match index {
        -4 => {
            let prev = rec.wndproc.map_or(0, |f| f as usize as isize);
            rec.wndproc = if new_val == 0 {
                None
            } else {
                Some(unsafe { std::mem::transmute::<usize, WndProc>(new_val as usize) })
            };
            prev
        }
        -16 => {
            let prev = rec.style as isize;
            rec.style = new_val as u32;
            prev
        }
        -20 => {
            let prev = rec.ex_style as isize;
            rec.ex_style = new_val as u32;
            prev
        }
        -21 => {
            let prev = rec.user_data;
            rec.user_data = new_val;
            prev
        }
        _ => 0,
    }
}

unsafe extern "win64" fn get_window_long_w(hwnd: usize, index: i32) -> i32 {
    unsafe { get_window_long_ptr_w(hwnd, index) as i32 }
}

unsafe extern "win64" fn set_window_long_w(hwnd: usize, index: i32, new_val: i32) -> i32 {
    unsafe { set_window_long_ptr_w(hwnd, index, new_val as isize) as i32 }
}

unsafe extern "win64" fn get_prop_w(hwnd: usize, name: *const u16) -> usize {
    let key = read_wstr(name);
    WSI.lock()
        .ok()
        .and_then(|st| st.windows.get(&hwnd)?.props.get(&key).copied())
        .unwrap_or(0)
}

unsafe extern "win64" fn set_prop_w(hwnd: usize, name: *const u16, data: usize) -> i32 {
    let key = read_wstr(name);
    if let Ok(mut st) = WSI.lock() {
        if let Some(rec) = st.windows.get_mut(&hwnd) {
            rec.props.insert(key, data);
            return 1;
        }
    }
    0
}

unsafe extern "win64" fn remove_prop_w(hwnd: usize, name: *const u16) -> usize {
    let key = read_wstr(name);
    WSI.lock()
        .ok()
        .and_then(|mut st| st.windows.get_mut(&hwnd)?.props.remove(&key))
        .unwrap_or(0)
}

unsafe extern "win64" fn call_window_proc_w(
    prev_wnd_func: Option<WndProc>,
    hwnd: usize,
    msg: u32,
    wparam: usize,
    lparam: isize,
) -> isize {
    if let Some(f) = prev_wnd_func {
        unsafe { f(hwnd, msg, wparam, lparam) }
    } else {
        0
    }
}

unsafe extern "win64" fn peek_message_a(
    lp_msg: *mut Msg,
    _hwnd: usize,
    _min: u32,
    _max: u32,
    remove_msg: u32,
) -> i32 {
    let _ = ensure_wsi_actor();
    let Ok(mut st) = WSI.lock() else { return 0 };
    let msg = if (remove_msg & PM_REMOVE) != 0 {
        st.messages.pop_front()
    } else {
        st.messages.front().copied()
    };
    if let Some(m) = msg {
        if !lp_msg.is_null() {
            unsafe { *lp_msg = m };
        }
        1
    } else {
        0
    }
}

unsafe extern "win64" fn get_message_a(lp_msg: *mut Msg, hwnd: usize, min: u32, max: u32) -> i32 {
    if unsafe { peek_message_a(lp_msg, hwnd, min, max, PM_REMOVE) } != 0 {
        let is_quit = !lp_msg.is_null() && unsafe { (*lp_msg).message == WM_QUIT };
        return i32::from(!is_quit);
    }
    std::thread::sleep(std::time::Duration::from_millis(1));
    if !lp_msg.is_null() {
        unsafe { *lp_msg = Msg::default() };
    }
    1
}

unsafe extern "win64" fn translate_message(_lp_msg: *const Msg) -> i32 {
    0
}

unsafe extern "win64" fn dispatch_message_a(lp_msg: *const Msg) -> isize {
    if lp_msg.is_null() {
        return 0;
    }
    let msg = unsafe { *lp_msg };
    let wndproc = WSI
        .lock()
        .ok()
        .and_then(|st| st.windows.get(&msg.hwnd)?.wndproc);
    if let Some(proc_fn) = wndproc {
        unsafe { proc_fn(msg.hwnd, msg.message, msg.wparam, msg.lparam) }
    } else {
        0
    }
}

unsafe extern "win64" fn def_window_proc_a(
    hwnd: usize,
    msg: u32,
    _wparam: usize,
    _lparam: isize,
) -> isize {
    if msg == WM_CLOSE {
        unsafe { destroy_window(hwnd) };
    }
    0
}

unsafe extern "win64" fn post_message_a(
    hwnd: usize,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> i32 {
    if let Ok(mut st) = WSI.lock() {
        st.push_msg(Msg {
            hwnd,
            message,
            wparam,
            lparam,
            ..Default::default()
        });
        1
    } else {
        0
    }
}

unsafe extern "win64" fn send_message_a(
    hwnd: usize,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> isize {
    let wndproc = WSI
        .lock()
        .ok()
        .and_then(|st| st.windows.get(&hwnd)?.wndproc);
    if let Some(proc_fn) = wndproc {
        unsafe { proc_fn(hwnd, message, wparam, lparam) }
    } else {
        0
    }
}

unsafe extern "win64" fn post_quit_message(exit_code: i32) {
    if let Ok(mut st) = WSI.lock() {
        st.quit_posted = true;
        st.quit_code = exit_code;
        let hwnd = st.active_hwnd;
        st.push_msg(Msg {
            hwnd,
            message: WM_QUIT,
            wparam: exit_code as usize,
            ..Default::default()
        });
    }
}

unsafe extern "win64" fn get_foreground_window() -> usize {
    WSI.lock().map(|st| st.active_hwnd).unwrap_or(0)
}

unsafe extern "win64" fn set_focus(hwnd: usize) -> usize {
    if let Ok(mut st) = WSI.lock() {
        let prev = st.active_hwnd;
        st.active_hwnd = hwnd;
        prev
    } else {
        0
    }
}

unsafe extern "win64" fn set_foreground_window(hwnd: usize) -> i32 {
    if let Ok(mut st) = WSI.lock() {
        st.active_hwnd = hwnd;
        1
    } else {
        0
    }
}

unsafe extern "win64" fn get_window_thread_process_id(_hwnd: usize, pid: *mut u32) -> u32 {
    let cur_pid = std::process::id();
    if !pid.is_null() {
        unsafe { *pid = cur_pid };
    }
    unsafe { libc::syscall(libc::SYS_gettid) as u32 }
}

unsafe extern "win64" fn get_system_metrics(index: i32) -> i32 {
    match index {
        0 | 78 => 1920,
        1 | 79 => 1080,
        80 => 1,
        _ => 0,
    }
}

unsafe extern "win64" fn system_parameters_info_w(
    _action: u32,
    _param: u32,
    _pv_param: *mut c_void,
    _win_ini: u32,
) -> i32 {
    1
}

unsafe extern "win64" fn set_cursor(cursor: usize) -> usize {
    cursor
}

unsafe extern "win64" fn load_cursor(_instance: usize, _name: *const c_void) -> usize {
    0x1001
}

unsafe extern "win64" fn show_cursor(show: i32) -> i32 {
    let next = if show != 0 {
        CURSOR_SHOW_COUNT.fetch_add(1, Ordering::Relaxed) + 1
    } else {
        CURSOR_SHOW_COUNT.fetch_sub(1, Ordering::Relaxed) - 1
    };
    if let Some(actor) = ensure_wsi_actor() {
        let _ = actor.tx.send(WsiCmd::ShowCursor { show: next >= 0 });
    }
    next
}

unsafe extern "win64" fn clip_cursor(rect: *const Rect) -> i32 {
    let active = WSI.lock().ok().map(|st| st.active_hwnd).unwrap_or(0);
    if active != 0 {
        let _ = set_relative_mouse_mode(active, !rect.is_null());
    }
    1
}

unsafe extern "win64" fn get_cursor_pos(pt: *mut Point) -> i32 {
    if pt.is_null() {
        return 0;
    }
    if let Ok(st) = WSI.lock() {
        unsafe {
            *pt = Point {
                x: st.mouse_x as i32,
                y: st.mouse_y as i32,
            };
        }
    }
    1
}

unsafe extern "win64" fn set_cursor_pos(x: i32, y: i32) -> i32 {
    if let Ok(mut st) = WSI.lock() {
        st.mouse_x = x as f32;
        st.mouse_y = y as f32;
    }
    1
}

unsafe extern "win64" fn get_async_key_state(vkey: i32) -> i16 {
    if !(0..256).contains(&vkey) {
        return 0;
    }
    if KEY_STATE[vkey as usize].load(Ordering::Relaxed) {
        -32768i16
    } else {
        0
    }
}

unsafe extern "win64" fn get_keyboard_state_win(buf: *mut u8) -> i32 {
    if buf.is_null() {
        return 0;
    }
    for i in 0..256 {
        let val = if KEY_STATE[i].load(Ordering::Relaxed) {
            0x80u8
        } else {
            0u8
        };
        unsafe { *buf.add(i) = val };
    }
    1
}

unsafe extern "win64" fn map_virtual_key_w(code: u32, map_type: u32) -> u32 {
    match map_type {
        0 => vk_to_sdl_scancode(code),
        1 | 3 => sdl_scancode_to_vk(code) as u32,
        2 => code,
        _ => 0,
    }
}

unsafe extern "win64" fn monitor_from_window(_hwnd: usize, _flags: u32) -> usize {
    0x2001
}

unsafe extern "win64" fn monitor_from_point(_pt: u64, _flags: u32) -> usize {
    0x2001
}

unsafe extern "win64" fn monitor_from_rect(_rect: *const Rect, _flags: u32) -> usize {
    0x2001
}

unsafe extern "win64" fn get_monitor_info_w(_monitor: usize, info: *mut MonitorInfo) -> i32 {
    if info.is_null() {
        return 0;
    }
    unsafe {
        (*info).rc_monitor = Rect {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        };
        (*info).rc_work = (*info).rc_monitor;
        (*info).dw_flags = 1;
    }
    1
}

unsafe extern "win64" fn message_box_a(
    _hwnd: usize,
    text: *const c_char,
    caption: *const c_char,
    _kind: u32,
) -> i32 {
    tracing::warn!(caption = %read_cstr(caption), text = %read_cstr(text), "MessageBoxA");
    1
}

unsafe extern "win64" fn message_box_w(
    _hwnd: usize,
    text: *const u16,
    caption: *const u16,
    _kind: u32,
) -> i32 {
    tracing::warn!(caption = %read_wstr(caption), text = %read_wstr(text), "MessageBoxW");
    1
}

unsafe extern "win64" fn get_desktop_window() -> usize {
    0x0000_0001
}

fn toggle_fullscreen_on_actor(api: &Sdl3Api, hwnd: usize) -> bool {
    let mut sdl_ptr = 0usize;
    let mut next_fs = false;
    if let Ok(mut st) = WSI.lock() {
        if let Some(rec) = st.windows.get_mut(&hwnd) {
            rec.fullscreen = !rec.fullscreen;
            next_fs = rec.fullscreen;
            sdl_ptr = rec.sdl_window;
        }
    }
    if sdl_ptr != 0 {
        return unsafe { (api.set_window_fullscreen)(sdl_ptr as *mut c_void, next_fs) };
    }
    false
}

pub fn toggle_fullscreen(hwnd: usize) -> bool {
    if is_wsi_actor_thread() {
        return load_sdl3().is_some_and(|api| toggle_fullscreen_on_actor(api, hwnd));
    }
    let mut sdl_ptr = 0usize;
    let mut next_fs = false;
    if let Ok(mut st) = WSI.lock() {
        if let Some(rec) = st.windows.get_mut(&hwnd) {
            rec.fullscreen = !rec.fullscreen;
            next_fs = rec.fullscreen;
            sdl_ptr = rec.sdl_window;
        }
    }
    if sdl_ptr != 0
        && let Some(actor) = ensure_wsi_actor()
    {
        let (tx, rx) = mpsc::sync_channel(1);
        if actor
            .tx
            .send(WsiCmd::SetFullscreen {
                sdl_window: sdl_ptr,
                fullscreen: next_fs,
                reply: tx,
            })
            .is_ok()
        {
            return rx.recv().unwrap_or(false);
        }
    }
    false
}

pub fn resolve(name: &str) -> Option<usize> {
    let addr = match name {
        "RegisterClassExA" | "RegisterClassA" => register_class_ex_a as *const () as usize,
        "RegisterClassExW" | "RegisterClassW" => register_class_ex_w as *const () as usize,
        "UnregisterClassA" => unregister_class_a as *const () as usize,
        "UnregisterClassW" => unregister_class_w as *const () as usize,
        "CreateWindowExA" => create_window_ex_a as *const () as usize,
        "CreateWindowExW" => create_window_ex_w as *const () as usize,
        "DestroyWindow" => destroy_window as *const () as usize,
        "ShowWindow" => show_window as *const () as usize,
        "UpdateWindow" => update_window as *const () as usize,
        "IsWindow" => is_window as *const () as usize,
        "IsWindowVisible" => is_window_visible as *const () as usize,
        "GetClientRect" => get_client_rect as *const () as usize,
        "GetWindowRect" => get_window_rect as *const () as usize,
        "SetWindowPos" => set_window_pos as *const () as usize,
        "MoveWindow" => move_window as *const () as usize,
        "AdjustWindowRect" => adjust_window_rect as *const () as usize,
        "AdjustWindowRectEx" => adjust_window_rect_ex as *const () as usize,
        "ClientToScreen" => client_to_screen as *const () as usize,
        "ScreenToClient" => screen_to_client as *const () as usize,
        "SetWindowTextA" => set_window_text_a as *const () as usize,
        "SetWindowTextW" => set_window_text_w as *const () as usize,
        "GetWindowTextA" => get_window_text_a as *const () as usize,
        "GetWindowTextW" => get_window_text_w as *const () as usize,
        "GetWindowTextLengthW" => get_window_text_length_w as *const () as usize,
        "GetWindowLongPtrA" | "GetWindowLongPtrW" => get_window_long_ptr_w as *const () as usize,
        "SetWindowLongPtrA" | "SetWindowLongPtrW" => set_window_long_ptr_w as *const () as usize,
        "GetWindowLongA" | "GetWindowLongW" => get_window_long_w as *const () as usize,
        "SetWindowLongA" | "SetWindowLongW" => set_window_long_w as *const () as usize,
        "GetPropW" => get_prop_w as *const () as usize,
        "SetPropW" => set_prop_w as *const () as usize,
        "RemovePropW" => remove_prop_w as *const () as usize,
        "CallWindowProcA" | "CallWindowProcW" => call_window_proc_w as *const () as usize,
        "PeekMessageA" | "PeekMessageW" => peek_message_a as *const () as usize,
        "GetMessageA" | "GetMessageW" => get_message_a as *const () as usize,
        "TranslateMessage" => translate_message as *const () as usize,
        "DispatchMessageA" | "DispatchMessageW" => dispatch_message_a as *const () as usize,
        "DefWindowProcA" | "DefWindowProcW" => def_window_proc_a as *const () as usize,
        "PostMessageA" | "PostMessageW" => post_message_a as *const () as usize,
        "SendMessageA" | "SendMessageW" => send_message_a as *const () as usize,
        "PostQuitMessage" => post_quit_message as *const () as usize,
        "GetForegroundWindow" | "GetActiveWindow" | "GetFocus" => {
            get_foreground_window as *const () as usize
        }
        "SetFocus" => set_focus as *const () as usize,
        "SetForegroundWindow" => set_foreground_window as *const () as usize,
        "GetWindowThreadProcessId" => get_window_thread_process_id as *const () as usize,
        "GetSystemMetrics" => get_system_metrics as *const () as usize,
        "SystemParametersInfoA" | "SystemParametersInfoW" => {
            system_parameters_info_w as *const () as usize
        }
        "SetCursor" => set_cursor as *const () as usize,
        "LoadCursorA" | "LoadCursorW" | "LoadIconA" | "LoadIconW" => {
            load_cursor as *const () as usize
        }
        "ShowCursor" => show_cursor as *const () as usize,
        "ClipCursor" => clip_cursor as *const () as usize,
        "GetCursorPos" => get_cursor_pos as *const () as usize,
        "SetCursorPos" => set_cursor_pos as *const () as usize,
        "GetAsyncKeyState" | "GetKeyState" => get_async_key_state as *const () as usize,
        "GetKeyboardState" => get_keyboard_state_win as *const () as usize,
        "MapVirtualKeyA" | "MapVirtualKeyW" => map_virtual_key_w as *const () as usize,
        "MonitorFromWindow" => monitor_from_window as *const () as usize,
        "MonitorFromPoint" => monitor_from_point as *const () as usize,
        "MonitorFromRect" => monitor_from_rect as *const () as usize,
        "GetMonitorInfoA" | "GetMonitorInfoW" => get_monitor_info_w as *const () as usize,
        "MessageBoxA" => message_box_a as *const () as usize,
        "MessageBoxW" => message_box_w as *const () as usize,
        "GetDesktopWindow" => get_desktop_window as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

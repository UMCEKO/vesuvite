//! The title's life cycle. A console title is never told it is closing:
//! quitting it or launching a new game first suspends it (its suspend
//! routines run, and it has a second to save) and then ends the process.
//! Closing the title's window does the same here; a new launch then starts
//! `larp` again, which waits for this process to be gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

#[cfg(windows)]
use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::GetCurrentProcess;
#[cfg(windows)]
use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, HMENU};
#[cfg(windows)]
use windows_sys::core::{PCSTR, PCWSTR, w};

#[cfg(not(windows))]
type HWND = *mut c_void;
#[cfg(not(windows))]
type HMENU = *mut c_void;
#[cfg(not(windows))]
type HINSTANCE = *mut c_void;
#[cfg(not(windows))]
type PCSTR = *const u8;
#[cfg(not(windows))]
type PCWSTR = *const u16;
#[cfg(not(windows))]
type WPARAM = usize;
#[cfg(not(windows))]
type LPARAM = isize;
#[cfg(not(windows))]
type LRESULT = isize;

use crate::{HleModule, hle_export};

type Routine = extern "win64" fn(quiesced: u8, context: *mut c_void);

/// Registration id, routine and context of each suspend routine.
static ROUTINES: Mutex<Vec<(usize, Routine, usize)>> = Mutex::new(Vec::new());

fn routines() -> MutexGuard<'static, Vec<(usize, Routine, usize)>> {
    ROUTINES.lock().unwrap_or_else(|e| e.into_inner())
}

/// How long the console lets suspend routines run before it ends the title.
const SUSPEND_DEADLINE: Duration = Duration::from_secs(1);

const ERROR_INVALID_PARAMETER: u32 = 87;

pub extern "win64" fn RegisterAppStateChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    let Some(routine) = routine else {
        return ERROR_INVALID_PARAMETER;
    };
    if registration.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    routines().push((id, routine, context as usize));
    // SAFETY: checked non-null; the title passes room for its registration.
    unsafe { registration.write(id) };
    0
}

pub extern "win64" fn UnregisterAppStateChangeNotification(registration: usize) {
    routines().retain(|&(id, ..)| id != registration);
}

#[cfg(windows)]
const TITLE_PROC: PCWSTR = w!("larp.wndproc");

#[cfg(not(windows))]
const TITLE_PROC_WIDE: &[u16] = &[
    b'l' as u16,
    b'a' as u16,
    b'r' as u16,
    b'p' as u16,
    b'.' as u16,
    b'w' as u16,
    b'n' as u16,
    b'd' as u16,
    b'p' as u16,
    b'r' as u16,
    b'o' as u16,
    b'c' as u16,
    0,
];

pub extern "win64" fn CreateWindowExW(
    ex_style: u32,
    class: PCWSTR,
    name: PCWSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    #[cfg(windows)]
    {
        let (x, y, width, height) = fit(parent, x, y, width, height);
        let hwnd = unsafe {
            wm::CreateWindowExW(
                ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
            )
        };
        hook(hwnd);
        hwnd
    }
    #[cfg(target_os = "linux")]
    {
        let create = crate::modules::files::host!(
            "user32.dll",
            "CreateWindowExW": extern "win64" fn(
                u32,
                PCWSTR,
                PCWSTR,
                u32,
                i32,
                i32,
                i32,
                i32,
                HWND,
                HMENU,
                HINSTANCE,
                *const c_void,
            ) -> HWND
        );
        let hwnd = create(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        );
        hook(hwnd);
        hwnd
    }
}

/// See [`CreateWindowExW`].
pub extern "win64" fn CreateWindowExA(
    ex_style: u32,
    class: PCSTR,
    name: PCSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    #[cfg(windows)]
    {
        let (x, y, width, height) = fit(parent, x, y, width, height);
        let hwnd = unsafe {
            wm::CreateWindowExA(
                ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
            )
        };
        hook(hwnd);
        hwnd
    }
    #[cfg(target_os = "linux")]
    {
        let create = crate::modules::files::host!(
            "user32.dll",
            "CreateWindowExA": extern "win64" fn(
                u32,
                PCSTR,
                PCSTR,
                u32,
                i32,
                i32,
                i32,
                i32,
                HWND,
                HMENU,
                HINSTANCE,
                *const c_void,
            ) -> HWND
        );
        let hwnd = create(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        );
        hook(hwnd);
        hwnd
    }
}

#[cfg(windows)]
fn fit(parent: HWND, x: i32, y: i32, width: i32, height: i32) -> (i32, i32, i32, i32) {
    let mut area = RECT::default();
    let known =
        unsafe { wm::SystemParametersInfoW(wm::SPI_GETWORKAREA, 0, (&raw mut area).cast(), 0) };
    let fitted = fit_into(&area, width, height);
    if !parent.is_null() || known == 0 || fitted == (width, height) {
        return (x, y, width, height);
    }
    tracing::debug!(width, height, to = ?fitted, "title window: fitted to the screen");
    let (w, h) = fitted;
    let left = area.left + (area.right - area.left - w) / 2;
    let top = area.top + (area.bottom - area.top - h) / 2;
    (left, top, w, h)
}

#[cfg(windows)]
fn fit_into(area: &RECT, width: i32, height: i32) -> (i32, i32) {
    let (aw, ah) = (area.right - area.left, area.bottom - area.top);
    if width <= 0 || height <= 0 || aw <= 0 || ah <= 0 || (width <= aw && height <= ah) {
        return (width, height);
    }
    let scale = f64::min(
        f64::from(aw) / f64::from(width),
        f64::from(ah) / f64::from(height),
    );
    (
        (f64::from(width) * scale) as i32,
        (f64::from(height) * scale) as i32,
    )
}

fn hook(hwnd: HWND) {
    if hwnd.is_null() {
        return;
    }
    #[cfg(windows)]
    {
        unsafe {
            let title = wm::GetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC);
            wm::SetPropW(hwnd, TITLE_PROC, title as *mut c_void);
            wm::SetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC, window_proc as *const () as isize);
        }
    }
    #[cfg(target_os = "linux")]
    {
        const GWLP_WNDPROC: i32 = -4;
        let get_long = crate::modules::files::host!(
            "user32.dll",
            "GetWindowLongPtrW": extern "win64" fn(HWND, i32) -> isize
        );
        let set_prop = crate::modules::files::host!(
            "user32.dll",
            "SetPropW": extern "win64" fn(HWND, PCWSTR, *mut c_void) -> i32
        );
        let set_long = crate::modules::files::host!(
            "user32.dll",
            "SetWindowLongPtrW": extern "win64" fn(HWND, i32, isize) -> isize
        );
        let title = get_long(hwnd, GWLP_WNDPROC);
        set_prop(hwnd, TITLE_PROC_WIDE.as_ptr(), title as *mut c_void);
        set_long(hwnd, GWLP_WNDPROC, window_proc as *const () as isize);
    }
    super::theme::apply(hwnd);
}

extern "win64" fn window_proc(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    #[cfg(windows)]
    {
        if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_CLOSE as usize {
            end_title("window closed", Box::new(|| {}));
            return 0;
        }
        if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_KEYMENU as usize {
            return 0;
        }
        if message == wm::WM_SETTINGCHANGE {
            super::theme::apply_for_setting(hwnd, lparam);
        }
        if larp_gpu::alt_enter(hwnd, message, wparam, lparam) {
            return 0;
        }
        if super::gameinput::mouse::handle_window_message(hwnd, message, wparam, lparam) {
            return 0;
        }
        unsafe {
            let title = wm::GetPropW(hwnd, TITLE_PROC);
            if message == wm::WM_NCDESTROY {
                wm::RemovePropW(hwnd, TITLE_PROC);
            }
            let title = std::mem::transmute::<*mut c_void, wm::WNDPROC>(title);
            wm::CallWindowProcW(title, hwnd, message, wparam, lparam)
        }
    }
    #[cfg(target_os = "linux")]
    {
        const WM_CLOSE: u32 = 0x0010;
        const WM_NCDESTROY: u32 = 0x0082;
        const WM_SYSCOMMAND: u32 = 0x0112;
        const SC_CLOSE: usize = 0xF060;
        const SC_KEYMENU: usize = 0xF100;
        if message == WM_CLOSE || (message == WM_SYSCOMMAND && wparam & 0xFFF0 == SC_CLOSE) {
            end_title("window closed", Box::new(|| {}));
            return 0;
        }
        if message == WM_SYSCOMMAND && wparam & 0xFFF0 == SC_KEYMENU {
            return 0;
        }
        if larp_gpu::alt_enter(hwnd, message, wparam, lparam) {
            return 0;
        }
        let get_prop = crate::modules::files::host!(
            "user32.dll",
            "GetPropW": extern "win64" fn(HWND, PCWSTR) -> *mut c_void
        );
        let remove_prop = crate::modules::files::host!(
            "user32.dll",
            "RemovePropW": extern "win64" fn(HWND, PCWSTR) -> *mut c_void
        );
        let call_proc = crate::modules::files::host!(
            "user32.dll",
            "CallWindowProcW": extern "win64" fn(*mut c_void, HWND, u32, WPARAM, LPARAM) -> LRESULT
        );
        let title = get_prop(hwnd, TITLE_PROC_WIDE.as_ptr());
        if message == WM_NCDESTROY {
            remove_prop(hwnd, TITLE_PROC_WIDE.as_ptr());
        }
        call_proc(title, hwnd, message, wparam, lparam)
    }
}

/// Suspends the title as the console does when it ends it, runs `then`
/// (once), then ends the process. Returns at once; later calls do nothing.
pub(crate) fn end_title(why: &'static str, then: Box<dyn FnOnce() + Send>) {
    static ENDING: AtomicBool = AtomicBool::new(false);
    if ENDING.swap(true, Ordering::SeqCst) {
        return;
    }
    let suspend = routines().clone();
    tracing::info!(routines = suspend.len(), "title: suspending ({why})");
    // Whoever comes first (the routines or the deadline) runs `then`; the
    // other waits for it, so the process never ends halfway through.
    let then = std::sync::Arc::new(Mutex::new(Some(then)));
    let finish = move |how: &str| {
        let mut then = then.lock().unwrap_or_else(|e| e.into_inner());
        tracing::info!("title: ending ({how})");
        if let Some(then) = then.take() {
            then();
        }
        end();
    };
    let late = finish.clone();
    // Not on the calling thread: titles hand the suspend to their window
    // thread and wait for it inside the routine.
    std::thread::spawn(move || {
        larp_tracy::thread_name("larp: title suspend routines");
        super::placement::title_thread();
        for (_, routine, context) in suspend {
            routine(1, context as *mut c_void);
        }
        finish("suspended");
    });
    std::thread::spawn(move || {
        std::thread::sleep(SUSPEND_DEADLINE);
        late("did not finish suspending in time");
    });
}

/// Set in the environment of a relaunched `larp`: an inherited handle
/// of the process it replaces.
const RELAUNCHED_FROM: &str = "LARP_RELAUNCHED_FROM";

/// Starts `larp` again with `args` (after the title has suspended); the
/// new process waits until this one has ended.
pub(crate) fn relaunch(args: Vec<std::ffi::OsString>) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
        let mut me: HANDLE = std::ptr::null_mut();
        let duplicated = unsafe {
            DuplicateHandle(
                GetCurrentProcess(),
                GetCurrentProcess(),
                GetCurrentProcess(),
                &mut me,
                0,
                1,
                DUPLICATE_SAME_ACCESS,
            )
        } != 0;
        let spawned = std::env::current_exe().and_then(|exe| {
            let mut command = std::process::Command::new(exe);
            command.args(&args);
            if duplicated {
                command.env(RELAUNCHED_FROM, (me as usize).to_string());
            }
            command.spawn()
        });
        match spawned {
            Ok(child) => tracing::info!(pid = child.id(), ?args, "relaunch: started"),
            Err(e) => tracing::warn!(%e, "relaunch: failed, the title just ends"),
        }
    }
    #[cfg(target_os = "linux")]
    {
        let pid = std::process::id();
        let spawned = std::env::current_exe().and_then(|exe| {
            let mut command = std::process::Command::new(exe);
            command.args(&args);
            command.env(RELAUNCHED_FROM, pid.to_string());
            command.spawn()
        });
        match spawned {
            Ok(child) => tracing::info!(pid = child.id(), ?args, "relaunch: started"),
            Err(e) => tracing::warn!(%e, "relaunch: failed, the title just ends"),
        }
    }
}

pub fn wait_for_previous() {
    let Some(raw) = std::env::var(RELAUNCHED_FROM)
        .ok()
        .and_then(|h| h.parse::<usize>().ok())
    else {
        return;
    };
    unsafe { std::env::remove_var(RELAUNCHED_FROM) };
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
        use windows_sys::Win32::System::Threading::WaitForSingleObject;
        let handle = raw as HANDLE;
        unsafe {
            WaitForSingleObject(handle, 30_000);
            CloseHandle(handle);
        }
    }
    #[cfg(target_os = "linux")]
    {
        let pid = raw as libc::pid_t;
        if pid <= 0 {
            return;
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while std::time::Instant::now() < deadline {
            if unsafe { libc::kill(pid, 0) } != 0
                && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }
}

fn end() {
    larp_gpu::pipeline::save_pipeline_cache();
    crate::os::sys::terminate_current_process(0);
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "lifecycle",
        dlls: &[
            "api-ms-win-core-psm-appnotify-*",
            "ext-ms-win-rtcore-ntuser-window-*",
        ],
        exports: vec![
            hle_export!(RegisterAppStateChangeNotification),
            hle_export!(UnregisterAppStateChangeNotification),
            hle_export!(CreateWindowExW),
            hle_export!(CreateWindowExA),
        ],
    }
}

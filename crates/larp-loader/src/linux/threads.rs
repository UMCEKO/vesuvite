use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};

use super::LoadedImage;
use crate::DLL_PROCESS_DETACH;

pub type Win64StartRoutine = unsafe extern "win64" fn(*mut c_void) -> u32;

const DLL_THREAD_ATTACH: u32 = 2;
const DLL_THREAD_DETACH: u32 = 3;
const DETACH_DEADLINE: Duration = Duration::from_secs(5);
const MAX_DUMP_FRAMES: usize = 40;

pub struct ThreadObject {
    pub exit_code: AtomicU32,
    pub exited: AtomicBool,
    pub tid: AtomicU32,
    pub suspend_count: AtomicI32,
    pub pthread_id: AtomicU64,
    start_gate: Mutex<bool>,
    start_cv: Condvar,
    exit_callbacks: Mutex<Vec<Box<dyn FnOnce() + Send>>>,
}

impl ThreadObject {
    fn new(suspended: bool, on_exit: Option<Box<dyn FnOnce() + Send>>) -> Self {
        let mut callbacks = Vec::new();
        if let Some(cb) = on_exit {
            callbacks.push(cb);
        }
        Self {
            exit_code: AtomicU32::new(0),
            exited: AtomicBool::new(false),
            tid: AtomicU32::new(0),
            suspend_count: AtomicI32::new(i32::from(suspended)),
            pthread_id: AtomicU64::new(0),
            start_gate: Mutex::new(!suspended),
            start_cv: Condvar::new(),
            exit_callbacks: Mutex::new(callbacks),
        }
    }

    pub fn resume(&self) -> u32 {
        loop {
            let cur = self.suspend_count.load(Ordering::Acquire);
            if cur <= 0 {
                return 0;
            }
            if self
                .suspend_count
                .compare_exchange(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                if cur == 1 {
                    let mut started = self.start_gate.lock().unwrap_or_else(|e| e.into_inner());
                    *started = true;
                    self.start_cv.notify_all();
                }
                return cur as u32;
            }
        }
    }

    pub fn suspend(&self) -> u32 {
        let prev = self.suspend_count.fetch_add(1, Ordering::AcqRel);
        prev.max(0) as u32
    }

    pub fn add_exit_callback(&self, cb: Box<dyn FnOnce() + Send>) {
        if self.exited.load(Ordering::Acquire) {
            cb();
            return;
        }
        let mut list = self
            .exit_callbacks
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.exited.load(Ordering::Acquire) {
            drop(list);
            cb();
        } else {
            list.push(cb);
        }
    }

    pub fn finish(&self, code: u32) {
        let callbacks = {
            let mut list = self
                .exit_callbacks
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if self.exited.load(Ordering::Acquire) {
                return;
            }
            self.exit_code.store(code, Ordering::Release);
            self.exited.store(true, Ordering::Release);
            std::mem::take(&mut *list)
        };
        for cb in callbacks {
            cb();
        }
    }
}

thread_local! {
    static CURRENT_THREAD: std::cell::RefCell<Option<Arc<ThreadObject>>> = const { std::cell::RefCell::new(None) };
}

pub fn current_or_register_thread() -> Arc<ThreadObject> {
    CURRENT_THREAD.with(|slot| {
        if let Some(obj) = slot.borrow().as_ref() {
            return Arc::clone(obj);
        }
        let obj = Arc::new(ThreadObject::new(false, None));
        let tid = unsafe { libc::syscall(libc::SYS_gettid) as u32 };
        let pthread = unsafe { libc::pthread_self() as u64 };
        obj.tid.store(tid, Ordering::Release);
        obj.pthread_id.store(pthread, Ordering::Release);
        *slot.borrow_mut() = Some(Arc::clone(&obj));
        obj
    })
}

pub fn finish_current_thread(code: u32) {
    super::teb::teardown_current_thread_teb();
    let obj = CURRENT_THREAD.with(|slot| slot.borrow_mut().take());
    if let Some(obj) = obj {
        obj.finish(code);
    }
}

struct ThreadBootstrap {
    entry: Win64StartRoutine,
    param: usize,
    handle_obj: Arc<ThreadObject>,
    ready: Arc<(Mutex<bool>, Condvar)>,
}

static DETACH_HOOK_ONCE: Once = Once::new();

fn ensure_detach_hook() {
    DETACH_HOOK_ONCE.call_once(|| {
        super::teb::set_thread_detach_hook(on_thread_detach);
    });
}

fn on_thread_detach() {
    notify_attached_images(DLL_THREAD_DETACH);
}

extern "C" fn thread_trampoline(arg: *mut c_void) -> *mut c_void {
    let bootstrap = unsafe { Box::from_raw(arg.cast::<ThreadBootstrap>()) };
    let _ = super::teb::init_thread_teb();
    let tid = unsafe { libc::syscall(libc::SYS_gettid) as u32 };
    bootstrap.handle_obj.tid.store(tid, Ordering::Release);
    CURRENT_THREAD.with(|slot| {
        *slot.borrow_mut() = Some(Arc::clone(&bootstrap.handle_obj));
    });
    {
        let (lock, cv) = &*bootstrap.ready;
        let mut ready = lock.lock().unwrap_or_else(|e| e.into_inner());
        *ready = true;
        cv.notify_all();
    }
    {
        let mut started = bootstrap
            .handle_obj
            .start_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while !*started {
            started = bootstrap
                .handle_obj
                .start_cv
                .wait(started)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
    notify_attached_images(DLL_THREAD_ATTACH);
    let code = unsafe { (bootstrap.entry)(bootstrap.param as *mut c_void) };
    super::teb::teardown_current_thread_teb();
    CURRENT_THREAD.with(|slot| {
        let _ = slot.borrow_mut().take();
    });
    bootstrap.handle_obj.finish(code);
    null_mut()
}

pub fn spawn_win64_thread(
    entry: Win64StartRoutine,
    param: *mut c_void,
    stack_size: usize,
    suspended: bool,
    on_exit: Option<Box<dyn FnOnce() + Send>>,
) -> Result<Arc<ThreadObject>> {
    ensure_detach_hook();
    super::signal::install_signal_handlers();

    let handle_obj = Arc::new(ThreadObject::new(suspended, on_exit));
    let ready = Arc::new((Mutex::new(false), Condvar::new()));
    let bootstrap = Box::new(ThreadBootstrap {
        entry,
        param: param as usize,
        handle_obj: handle_obj.clone(),
        ready: ready.clone(),
    });
    let raw = Box::into_raw(bootstrap);

    let mut attr: libc::pthread_attr_t = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::pthread_attr_init(&mut attr) };
    if rc != 0 {
        unsafe { drop(Box::from_raw(raw)) };
        bail!("pthread_attr_init failed: {rc}");
    }
    let _ = unsafe { libc::pthread_attr_setstacksize(&mut attr, stack_size.max(1 << 20)) };
    let _ = unsafe { libc::pthread_attr_setdetachstate(&mut attr, libc::PTHREAD_CREATE_DETACHED) };

    let mut pthread: libc::pthread_t = 0;
    let create_rc =
        unsafe { libc::pthread_create(&mut pthread, &attr, thread_trampoline, raw.cast()) };
    unsafe { libc::pthread_attr_destroy(&mut attr) };
    if create_rc != 0 {
        unsafe { drop(Box::from_raw(raw)) };
        bail!("pthread_create failed: {create_rc}");
    }
    handle_obj
        .pthread_id
        .store(pthread as u64, Ordering::Release);

    let (lock, cv) = &*ready;
    let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
    while !*done {
        done = cv.wait(done).unwrap_or_else(|e| e.into_inner());
    }
    Ok(handle_obj)
}

struct Mapped {
    image: Arc<LoadedImage>,
    attached: bool,
    quiet: bool,
}

static IMAGES: Mutex<Vec<Mapped>> = Mutex::new(Vec::new());
static EXITING: AtomicBool = AtomicBool::new(false);

fn images() -> std::sync::MutexGuard<'static, Vec<Mapped>> {
    IMAGES.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn mapped(image: &LoadedImage) {
    ensure_detach_hook();
    let image = Arc::new(image.clone());
    let mut list = images();
    list.retain(|m| m.image.base() != image.base());
    list.push(Mapped {
        image,
        attached: false,
        quiet: false,
    });
}

pub fn unmapped(base: usize) {
    images().retain(|m| m.image.base() != base);
}

pub fn attached(base: usize) {
    ensure_detach_hook();
    {
        let mut list = images();
        if let Some(i) = list.iter().position(|m| m.image.base() == base) {
            let mut m = list.remove(i);
            m.attached = true;
            list.push(m);
        }
    }
    static AT_EXIT: Once = Once::new();
    AT_EXIT.call_once(|| unsafe {
        libc::atexit(detach_all);
    });
}

pub fn detached(base: usize) {
    if let Some(m) = images().iter_mut().find(|m| m.image.base() == base) {
        m.attached = false;
    }
}

pub fn disable_thread_calls(base: usize) -> Option<bool> {
    let mut list = images();
    let m = list.iter_mut().find(|m| m.image.base() == base)?;
    if m.image.info().tls.is_some() {
        return Some(false);
    }
    m.quiet = true;
    Some(true)
}

pub(crate) fn notify_attached_images(reason: u32) {
    if EXITING.load(Ordering::SeqCst) {
        return;
    }
    let notify: Vec<_> = images()
        .iter()
        .filter(|m| m.attached)
        .map(|m| (m.image.clone(), !m.quiet))
        .collect();
    if notify.is_empty() {
        return;
    }
    let call_one = |(image, dll_main): &(Arc<LoadedImage>, bool)| {
        unsafe { image.notify(reason, *dll_main, null_mut()) };
    };
    if reason == DLL_THREAD_ATTACH {
        notify.iter().for_each(call_one);
    } else {
        notify.iter().rev().for_each(call_one);
    }
}

extern "C" fn detach_all() {
    let attached: Vec<_> = images()
        .iter_mut()
        .filter(|m| m.attached)
        .map(|m| {
            m.attached = false;
            m.image.clone()
        })
        .collect();
    let (dlls, exes): (Vec<_>, Vec<_>) =
        attached.into_iter().rev().partition(|i| i.info().is_dll());
    tracing::info!(
        images = dlls.len() + exes.len(),
        "process exit: detaching title images"
    );
    EXITING.store(true, Ordering::SeqCst);
    drop(std::thread::spawn(|| {
        std::thread::sleep(DETACH_DEADLINE);
        unsafe { libc::_exit(1) };
    }));
    for image in dlls.iter().chain(&exes) {
        unsafe {
            image.notify(
                DLL_PROCESS_DETACH,
                true,
                std::ptr::without_provenance_mut(1),
            )
        };
    }
}

struct DumpSlot {
    frames: UnsafeCell<[u64; MAX_DUMP_FRAMES]>,
    count: AtomicUsize,
}

unsafe impl Sync for DumpSlot {}

static DUMP_LOCK: Mutex<()> = Mutex::new(());
static DUMP_STATE: AtomicU32 = AtomicU32::new(0);
static DUMP_TARGET_TID: AtomicI32 = AtomicI32::new(0);
static DUMP_SLOT: DumpSlot = DumpSlot {
    frames: UnsafeCell::new([0; MAX_DUMP_FRAMES]),
    count: AtomicUsize::new(0),
};

pub fn on_stack_dump_signal(ucontext: *const libc::ucontext_t) {
    if ucontext.is_null() {
        return;
    }
    let tid = unsafe { libc::syscall(libc::SYS_gettid) as i32 };
    if DUMP_TARGET_TID.load(Ordering::Acquire) != tid {
        return;
    }
    if DUMP_STATE
        .compare_exchange(1, 3, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let ctx = unsafe { super::signal::ucontext_to_win64(&*ucontext) };
    let (low, high) = super::seh::current_stack_bounds();
    let buf = unsafe { &mut *DUMP_SLOT.frames.get() };
    let n = super::seh::unwind_into(ctx, low, high, buf);
    DUMP_SLOT.count.store(n, Ordering::Release);
    DUMP_STATE.store(2, Ordering::Release);
}

pub fn dump_stacks_on_schedule() {
    let Ok(list) = std::env::var("LARP_STACKS") else {
        return;
    };
    let mut times: Vec<f64> = list
        .split(',')
        .filter_map(|t| t.trim().parse().ok())
        .collect();
    times.sort_by(f64::total_cmp);
    let start = Instant::now();
    std::thread::spawn(move || {
        for t in times {
            let at = Duration::from_secs_f64(t.max(0.0));
            std::thread::sleep(at.saturating_sub(start.elapsed()));
            dump_stacks();
        }
    });
}

pub fn dump_stacks() {
    super::signal::install_signal_handlers();
    let _guard = DUMP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pid = unsafe { libc::getpid() };
    let me = unsafe { libc::syscall(libc::SYS_gettid) as libc::pid_t };
    let Ok(entries) = std::fs::read_dir("/proc/self/task") else {
        return;
    };
    let mut tids: Vec<libc::pid_t> = entries
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.parse::<libc::pid_t>().ok())
        .filter(|&tid| tid != me)
        .collect();
    tids.sort_unstable();
    eprintln!("larp: stacks of {} threads", tids.len());
    for tid in tids {
        DUMP_SLOT.count.store(0, Ordering::Relaxed);
        DUMP_TARGET_TID.store(tid, Ordering::Release);
        DUMP_STATE.store(1, Ordering::Release);
        let rc = unsafe { libc::syscall(libc::SYS_tgkill, pid, tid, libc::SIGUSR2) };
        let mut local_frames = [0u64; MAX_DUMP_FRAMES];
        let mut n = 0usize;
        if rc == 0 {
            let deadline = Instant::now() + Duration::from_millis(50);
            while DUMP_STATE.load(Ordering::Acquire) != 2 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_micros(500));
            }
            if DUMP_STATE
                .compare_exchange(1, 0, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                while DUMP_STATE.load(Ordering::Acquire) == 3 {
                    std::hint::spin_loop();
                }
                if DUMP_STATE.load(Ordering::Acquire) == 2 {
                    n = DUMP_SLOT.count.load(Ordering::Acquire).min(MAX_DUMP_FRAMES);
                    let src = unsafe { &*DUMP_SLOT.frames.get() };
                    local_frames[..n].copy_from_slice(&src[..n]);
                }
            }
        }
        DUMP_TARGET_TID.store(0, Ordering::Release);
        DUMP_STATE.store(0, Ordering::Release);
        let name = std::fs::read_to_string(format!("/proc/self/task/{tid}/comm"))
            .map(|s| s.trim().to_owned())
            .unwrap_or_default();
        eprintln!("  thread {tid} \"{name}\"");
        for (i, &pc) in local_frames[..n].iter().enumerate() {
            eprintln!("    #{i:<2} {}", super::locate(pc as usize));
        }
    }
}

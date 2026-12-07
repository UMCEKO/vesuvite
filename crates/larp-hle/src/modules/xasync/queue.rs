use super::*;

pub(super) const WORK: u32 = 0;
pub(super) const COMPLETION: u32 = 1;
pub(super) const INFINITE: u32 = u32::MAX;

pub(super) type Callback = extern "win64" fn(*mut c_void, bool);
pub(super) type MonitorCallback = extern "win64" fn(*mut c_void, *const Queue, u32);
pub(super) type TerminatedCallback = extern "win64" fn(*mut c_void);
pub(super) type CompletionRoutine = extern "win64" fn(*mut AsyncBlock);
pub(super) type Provider = extern "win64" fn(u32, *const ProviderData) -> HRESULT;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Manual,
    ThreadPool,
    Serialized,
    Immediate,
}

impl Mode {
    pub(super) fn from_raw(mode: u32) -> Option<Mode> {
        [
            Mode::Manual,
            Mode::ThreadPool,
            Mode::Serialized,
            Mode::Immediate,
        ]
        .get(mode as usize)
        .copied()
    }
}

/// A title callback and its context (addresses, so tasks can cross threads).
#[derive(Clone, Copy)]
pub(super) struct Task {
    context: usize,
    callback: usize,
}

impl Task {
    pub(super) fn new(context: *mut c_void, callback: Callback) -> Task {
        Task {
            context: context as usize,
            callback: callback as usize,
        }
    }

    pub(super) fn run(self, canceled: bool) {
        // SAFETY: built from a `Callback` in `new`.
        let callback: Callback = unsafe { std::mem::transmute(self.callback) };
        callback(self.context as *mut c_void, canceled);
    }
}

pub(super) struct Port {
    pub(super) mode: Mode,
    pub(super) tasks: Mutex<VecDeque<Task>>,
    pub(super) ready: Condvar,
}

impl Port {
    pub(super) fn new(mode: Mode) -> Arc<Port> {
        let port = Arc::new(Port {
            mode,
            tasks: Mutex::default(),
            ready: Condvar::new(),
        });
        if mode == Mode::Serialized {
            // The worker ends once it holds the last reference (every queue
            // using the port is closed) and nothing is left to run.
            let worker = port.clone();
            std::thread::spawn(move || {
                larp_tracy::thread_name("xasync: serialized port");
                super::super::placement::title_thread();
                loop {
                    match worker.take(1000, || false) {
                        Some(task) => task.run(false),
                        None if Arc::strong_count(&worker) == 1 => break,
                        None => {}
                    }
                }
            });
        }
        port
    }

    pub(super) fn submit(&self, task: Task, terminated: &AtomicBool) -> bool {
        match self.mode {
            Mode::Immediate => {
                if terminated.load(Ordering::Acquire) {
                    return false;
                }
                task.run(false);
                true
            }
            Mode::ThreadPool => {
                if terminated.load(Ordering::Acquire) {
                    return false;
                }
                POOL.submit(task);
                true
            }
            Mode::Manual | Mode::Serialized => {
                let mut tasks = lock(&self.tasks);
                if terminated.load(Ordering::Acquire) {
                    return false;
                }
                tasks.push_back(task);
                drop(tasks);
                self.ready.notify_one();
                true
            }
        }
    }

    /// The next queued task, waiting up to `timeout_ms`, or until `ended`
    /// (checked whenever the port is woken) says no task will come.
    pub(super) fn take(&self, timeout_ms: u32, ended: impl Fn() -> bool) -> Option<Task> {
        let waiting = |t: &mut VecDeque<Task>| t.is_empty() && !ended();
        let tasks = lock(&self.tasks);
        let mut tasks = if timeout_ms == INFINITE {
            self.ready
                .wait_while(tasks, waiting)
                .unwrap_or_else(|e| e.into_inner())
        } else {
            let timeout = Duration::from_millis(timeout_ms.into());
            self.ready
                .wait_timeout_while(tasks, timeout, waiting)
                .unwrap_or_else(|e| e.into_inner())
                .0
        };
        tasks.pop_front()
    }
}

/// The thread pool behind thread-pool ports: idle workers are reused, and a
/// new one starts whenever more tasks wait than workers idle, so a callback
/// that blocks on another never starves it. Workers stay for reuse.
pub(super) struct Pool {
    /// Queued tasks and the number of idle workers.
    pub(super) state: Mutex<(VecDeque<Task>, usize)>,
    pub(super) ready: Condvar,
}

pub(super) static POOL: Pool = Pool {
    state: Mutex::new((VecDeque::new(), 0)),
    ready: Condvar::new(),
};

impl Pool {
    pub(super) fn submit(&'static self, task: Task) {
        let mut state = lock(&self.state);
        state.0.push_back(task);
        if state.0.len() > state.1 {
            std::thread::spawn(move || {
                larp_tracy::thread_name("xasync: worker");
                super::super::placement::title_thread();
                self.work()
            });
        } else {
            self.ready.notify_one();
        }
    }

    pub(super) fn work(&self) {
        let mut state = lock(&self.state);
        loop {
            while state.0.is_empty() {
                state.1 += 1;
                state = self.ready.wait(state).unwrap_or_else(|e| e.into_inner());
                state.1 -= 1;
            }
            let task = state.0.pop_front();
            drop(state);
            if let Some(task) = task {
                task.run(false);
            }
            state = lock(&self.state);
        }
    }
}

/// A queue handle is `Arc::into_raw` of this; duplicating and closing a
/// handle add and drop a reference.
pub struct Queue {
    pub(super) ports: [Arc<Port>; 2],
    pub(super) monitors: Mutex<Vec<(u64, usize, usize)>>,
    pub(super) terminated: AtomicBool,
}

impl Queue {
    pub(super) fn new(ports: [Arc<Port>; 2]) -> Arc<Queue> {
        Arc::new(Queue {
            ports,
            monitors: Mutex::default(),
            terminated: AtomicBool::new(false),
        })
    }

    pub(super) fn submit(self: &Arc<Self>, port: u32, delay_ms: u32, task: Task) -> HRESULT {
        if port > COMPLETION {
            return E_INVALIDARG;
        }
        if self.terminated.load(Ordering::Acquire) {
            return E_ABORT;
        }
        if delay_ms == 0 {
            if !self.deliver(port, task) {
                return E_ABORT;
            }
        } else {
            let queue = self.clone();
            std::thread::spawn(move || {
                // (It delivers: the title's monitor callbacks, and an immediate port's task.)
                super::super::placement::title_thread();
                std::thread::sleep(Duration::from_millis(delay_ms.into()));
                if !queue.deliver(port, task) {
                    task.run(true);
                }
            });
        }
        S_OK
    }

    /// Delivers `task` unless the queue was terminated; returns `false` if terminated.
    pub(super) fn deliver(self: &Arc<Self>, port: u32, task: Task) -> bool {
        if !self.ports[port as usize].submit(task, &self.terminated) {
            return false;
        }
        // Copied out: a monitor may unregister itself.
        let monitors = lock(&self.monitors).clone();
        for (_, context, callback) in monitors {
            // SAFETY: stored from a `MonitorCallback` in `register_monitor`.
            let callback: MonitorCallback = unsafe { std::mem::transmute(callback) };
            callback(context as *mut c_void, Arc::as_ptr(self), port);
        }
        true
    }
}

pub(super) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The process queue: `None` until first used (then a thread-pool queue),
/// `Some(None)` once the title clears it.
pub(super) static PROCESS_QUEUE: Mutex<Option<Option<Arc<Queue>>>> = Mutex::new(None);

pub(super) fn process_queue() -> Option<Arc<Queue>> {
    lock(&PROCESS_QUEUE)
        .get_or_insert_with(|| {
            Some(Queue::new([
                Port::new(Mode::ThreadPool),
                Port::new(Mode::ThreadPool),
            ]))
        })
        .clone()
}

/// A new reference to the queue behind `handle` (null: the process queue).
pub(super) fn queue(handle: *const Queue) -> Option<Arc<Queue>> {
    if handle.is_null() {
        return process_queue();
    }
    // SAFETY: a handle we returned, which the title has not closed.
    unsafe {
        Arc::increment_strong_count(handle);
        Some(Arc::from_raw(handle))
    }
}

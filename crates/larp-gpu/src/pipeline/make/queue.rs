#[allow(unused_imports)]
use super::*;

/// Where a pipeline stands with the makers.
pub(super) const NOT_QUEUED: u8 = 0;
/// Listed, or created by the title, and asked for by nothing yet.
pub(super) const QUEUED: u8 = 1;
/// Listed and drawn with in an earlier run ([`created::drawn`]): ahead of the other queued, behind the asked for.
pub(super) const HOT: u8 = 2;
/// A draw or dispatch asks for it now ([`ready`]): ahead of the queued.
pub(super) const REQUESTED: u8 = 3;
pub(super) const MAKING: u8 = 4;

pub(super) struct Queue {
    /// Graphics pipelines draws of earlier runs asked for, made before the compute and the other queued.
    pub(super) hot: VecDeque<Arc<Pending>>,
    /// Compute pipelines, made ahead of the graphics variants: the slowest to make start with every worker free.
    pub(super) compute_queued: VecDeque<Arc<Pending>>,
    pub(super) queued: VecDeque<Arc<Pending>>,
    pub(super) requested: VecDeque<Arc<Pending>>,
}

impl Queue {
    pub(super) const fn new() -> Self {
        Self {
            hot: VecDeque::new(),
            compute_queued: VecDeque::new(),
            queued: VecDeque::new(),
            requested: VecDeque::new(),
        }
    }

    /// Queues a pipeline, or raises a queued one (hot, or among those asked for); returns whether it is new, or `None` if nothing changed.
    pub(super) fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if priority == HOT {
            self.hot.push_back(p.clone());
        } else if p.computes() {
            self.compute_queued.push_back(p.clone());
        } else {
            self.queued.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    #[allow(dead_code)]
    pub(super) fn pop(&mut self) -> Option<Arc<Pending>> {
        self.pop_requested().or_else(|| self.pop_background())
    }

    pub(super) fn pop_requested(&mut self) -> Option<Arc<Pending>> {
        // A requested entry can have been claimed by a title thread ([`claim`]).
        let p = std::iter::from_fn(|| self.requested.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED)?;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }

    pub(super) fn pop_background(&mut self) -> Option<Arc<Pending>> {
        // A queued entry can have been asked for since, and claimed.
        let p = std::iter::from_fn(|| self.hot.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) == HOT)
            .or_else(|| {
                std::iter::from_fn(|| self.compute_queued.pop_front())
                    .find(|p| p.queue_state.load(Ordering::Relaxed) == QUEUED)
            })
            .or_else(|| {
                std::iter::from_fn(|| self.queued.pop_front())
                    .find(|p| p.queue_state.load(Ordering::Relaxed) == QUEUED)
            })?;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }
}
pub(super) static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
pub(super) static AVAILABLE: Condvar = Condvar::new();

/// Queues `p`, or puts it ahead of the queued for a draw that asks. Queue changes and worker claims happen under the same lock.
pub(super) fn start(p: &Arc<Pending>, priority: u8) {
    // An ask looks under the lock ([`Queue::push`]): a worker may be about to release the pipeline it is making.
    if priority != REQUESTED && p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        AVAILABLE.notify_one();
    }
}

#[allow(dead_code)]
pub(super) fn next() -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(p) = queue.pop() {
            return p;
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

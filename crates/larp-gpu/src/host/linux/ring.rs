#[allow(unused_imports)]
use super::*;

pub(super) struct Retired(#[allow(dead_code)] pub(super) Box<dyn std::any::Any>);
unsafe impl Send for Retired {}

pub(crate) fn retire<T: 'static>(object: T) {
    if let Some(h) = host() {
        h.retire_object(Retired(Box::new(object)));
    } else {
        drop(object);
    }
}

pub(crate) fn retire_release<T: Send + 'static>(_bytes: usize, object: T) {
    retire(object);
}

pub(crate) fn reap_now<T: Send + 'static>(_bytes: usize, object: T) {
    drop(object);
}

pub(crate) fn retired_waiting() -> usize {
    host_if_initialized().map_or(0, |h| h.retired_objects.lock().unwrap_or_else(|e| e.into_inner()).len())
}

pub(crate) fn shown_client_size() -> Option<[u32; 2]> {
    let h = host()?;
    let sc = h.swapchain.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|s| s.handle)?;
    h.backend.swapchain_client_size(sc)
}

pub(crate) fn shown_dpi() -> Option<(u32, u32)> {
    let h = host()?;
    let sc = h.swapchain.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|s| s.handle)?;
    h.backend.swapchain_dpi(sc)
}

pub(super) struct SwapchainState {
    pub(super) handle: SwapchainHandle,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) format: DxgiFormat,
    pub(super) hdr: bool,
}

pub(super) fn swap_format(format: DxgiFormat) -> Option<DxgiFormat> {
    Some(match format.0 {
        27..=32 => DxgiFormat::R8G8B8A8_UNORM,
        87 | 90 | 91 => DxgiFormat::B8G8R8A8_UNORM,
        23..=25 => DxgiFormat::R10G10B10A2_UNORM,
        9..=14 => DxgiFormat::R16G16B16A16_FLOAT,
        _ => return None,
    })
}

pub(super) struct PresentSlot {
    pub(super) cmd: CmdListHandle,
    pub(super) fence_val: u64,
    pub(super) held_planes: Vec<Arc<crate::resource::HostTexture>>,
    pub(super) held_overlay: Vec<OwnedBuffer>,
}

#[derive(Default)]
pub(super) struct PresentPool {
    pub(super) slots: Vec<PresentSlot>,
    pub(super) next: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RingReserve {
    pub(super) offset: u64,
    pub(super) new_head: u64,
    pub(super) consumed: u64,
}

pub(super) struct UploadRingState {
    pub(super) cap: u64,
    pub(super) head: u64,
    pub(super) tail: u64,
    pub(super) used: u64,
    pub(super) in_flight: VecDeque<(u64, u64)>,
}

impl UploadRingState {
    pub(super) fn new(cap: u64) -> Self {
        Self { cap, head: 0, tail: 0, used: 0, in_flight: VecDeque::new() }
    }

    pub(super) fn reclaim(&mut self, completed_fence: u64) {
        while let Some(&(len, fence)) = self.in_flight.front() {
            if fence <= completed_fence {
                self.in_flight.pop_front();
                self.used = self.used.saturating_sub(len);
                self.tail = if self.cap > 0 { (self.tail + len) % self.cap } else { 0 };
            } else {
                break;
            }
        }
        if self.in_flight.is_empty() {
            self.head = 0;
            self.tail = 0;
            self.used = 0;
        }
    }

    pub(super) fn reserve(&mut self, completed_fence: u64, size: u64) -> Option<RingReserve> {
        self.reclaim(completed_fence);
        if size == 0 || self.cap == 0 {
            return None;
        }
        let aligned = size.checked_next_multiple_of(256)?;
        if aligned > self.cap {
            return None;
        }
        if self.head.checked_add(aligned)? <= self.cap {
            if self.used.checked_add(aligned)? <= self.cap {
                let offset = self.head;
                let new_head = (self.head + aligned) % self.cap;
                return Some(RingReserve { offset, new_head, consumed: aligned });
            }
            return None;
        }
        let pad = self.cap - self.head;
        let consumed = pad.checked_add(aligned)?;
        if self.used.checked_add(consumed)? <= self.cap {
            let new_head = aligned % self.cap;
            return Some(RingReserve { offset: 0, new_head, consumed });
        }
        None
    }

    pub(super) fn commit(&mut self, reserve: RingReserve, fence_val: u64) {
        self.head = reserve.new_head;
        self.used = self.used.saturating_add(reserve.consumed);
        self.in_flight.push_back((reserve.consumed, fence_val));
    }
}

pub(super) struct CardUploadRing {
    pub(super) buffer: OwnedBuffer,
    pub(super) ptr: *mut u8,
    pub(super) state: UploadRingState,
}

// SAFETY: persistently mapped upload ring pointer is synchronized by the ring mutex and GPU fence tracking.
unsafe impl Send for CardUploadRing {}

#[derive(Default)]
pub(super) struct CopyQueueBatch {
    pub(super) cmd: Option<CmdListHandle>,
    pub(super) fence_val: Option<u64>,
    pub(super) held: Vec<Box<dyn std::any::Any + Send>>,
    pub(super) copy_send_stats: (u64, u64),
    pub(super) small_send_stats: (u64, u64),
}

#[derive(Default)]
pub(super) struct SideSendBatch {
    pub(super) cmd: Option<CmdListHandle>,
    pub(super) held: Vec<Box<dyn std::any::Any + Send>>,
    pub(super) card_seq: Option<u64>,
    pub(super) card_ring_reserve: Option<RingReserve>,
    pub(super) card_sync_stats: (u64, u64),
    pub(super) small_send_stats: (u64, u64),
    pub(super) object_hosts: Vec<Arc<crate::resource::HostTexture>>,
    pub(super) slab_copy_dsts: Vec<BufferId>,
    pub(super) war_reads: Vec<war_diag::WarRange>,
}

pub(super) struct CardFetchSpan {
    pub(super) shadow: Arc<crate::shadow::Shadow>,
    pub(super) addr: usize,
    pub(super) len: usize,
    pub(super) from: usize,
    pub(super) n: usize,
    pub(super) off: u64,
}

pub(super) struct CardFetch {
    pub(super) cmd: CmdListHandle,
    pub(super) rb: BufferId,
    pub(super) spans: Vec<CardFetchSpan>,
    pub(super) unspanned: Vec<(Arc<crate::shadow::Shadow>, usize, usize)>,
    pub(super) fetched_after: u64,
}

#[derive(Default)]
pub(super) struct InFlightSubmit {
    pub(super) fence_val: u64,
    pub(super) submission: u64,
    pub(super) copy_cmd: Option<CmdListHandle>,
    pub(super) side_cmd: Option<CmdListHandle>,
    pub(super) behind_cmd: Option<CmdListHandle>,
    pub(super) detached: Option<(Vec<crate::list::Detached>, Vec<usize>)>,
    pub(super) _held: Vec<Box<dyn std::any::Any + Send>>,
    pub(super) _dyn_slots: Vec<HeldDynSlots>,
    pub(super) _copies_held: Vec<FastMap<usize, Arc<crate::shadow::Shadow>>>,
    pub(super) _step_shadows: Vec<Arc<crate::shadow::Shadow>>,
    pub(super) _textures_held: Vec<FastMap<usize, Arc<crate::resource::HostTexture>>>,
    pub(super) _twins_held: Vec<FastMap<usize, Arc<crate::resource::Twin>>>,
    pub(super) _open_objects: Vec<FastMap<usize, Arc<crate::bufobj::Object>>>,
    pub(super) _wrote: Vec<FastMap<usize, Arc<crate::resource::HostTexture>>>,
    pub(super) _readbacks: Vec<Vec<crate::copyback::readbacks::Writes>>,
    pub(super) _entries: Vec<Vec<(Arc<crate::resource::HostTexture>, [u32; 6], u32)>>,
    pub(super) backs: Vec<(OwnedBuffer, usize, [usize; 3])>,
    pub(super) writes: Vec<(usize, crate::queue::Written, usize)>,
    pub(super) texture_backs: Vec<crate::copyback::Back>,
    pub(super) readback_backs: Vec<crate::copyback::readbacks::Back>,
    pub(super) gpu_writes: Vec<(Arc<crate::shadow::Shadow>, usize, usize)>,
    pub(super) card_fetch: Option<CardFetch>,
    pub(super) signals: Vec<(usize, u64)>,
}

#[derive(Default)]
pub(super) struct InFlightQueue {
    pub(super) entries: VecDeque<InFlightSubmit>,
    pub(super) reaping: bool,
    pub(super) reaping_signals: Vec<(usize, u64)>,
    pub(super) reaping_writes: Vec<(usize, crate::queue::Written, usize)>,
    pub(super) reaping_ranges: Vec<(usize, usize, usize)>,
}

pub(super) static LATE_POKE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

pub(super) struct StagedGfx(Mutex<Vec<CmdListHandle>>);

impl StagedGfx {
    pub(super) const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    pub(super) fn push(&self, cmd: CmdListHandle) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(cmd);
    }

    pub(super) fn take(&self) -> Vec<CmdListHandle> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }
}

pub(super) static STAGED_GFX: StagedGfx = StagedGfx::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum SubmitSource {
    Main = 0,
    Copy = 1,
    Staged = 2,
    Present = 3,
    Wait = 4,
    Bridge = 5,
    Sparse = 6,
    Other = 7,
}

impl SubmitSource {
    pub(super) const N: usize = 8;
}

pub(super) struct SubmitTally([AtomicU64; SubmitSource::N]);

impl SubmitTally {
    pub(super) const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; SubmitSource::N])
    }

    pub(super) fn note(&self, s: SubmitSource) {
        self.0[s as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn take(&self) -> [u64; SubmitSource::N] {
        std::array::from_fn(|i| self.0[i].swap(0, Ordering::Relaxed))
    }
}

pub(super) static SUBMIT_TALLY: SubmitTally = SubmitTally::new();

pub(super) fn poke_late_helper() {
    start_reaper();
    let mut poked = LATE_POKE.0.lock().unwrap_or_else(|e| e.into_inner());
    *poked = true;
    drop(poked);
    LATE_POKE.1.notify_one();
}

pub(super) enum ExecBatch<'a> {
    Borrowed(&'a [&'a HostList]),
    Detached(Vec<crate::list::Detached>, Vec<usize>),
}

pub(super) fn start_reaper() {
    static STARTED_REAPER: std::sync::Once = std::sync::Once::new();
    STARTED_REAPER.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("larp-late-wait".to_owned())
            .spawn(|| {
                frame_thread();
                loop {
                    {
                        let mut poked = LATE_POKE.0.lock().unwrap_or_else(|e| e.into_inner());
                        while !*poked {
                            poked = LATE_POKE.1.wait(poked).unwrap_or_else(|e| e.into_inner());
                        }
                        *poked = false;
                    }
                    crate::queue::release_held(false, crate::queue::Releaser::Helper);
                }
            });
        let _ = std::thread::Builder::new()
            .name("larp-gpu-reaper".to_owned())
            .spawn(|| {
                frame_thread();
                let Some(h) = host() else { return };
                loop {
                    let target = {
                        let mut q = h.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                        while q.entries.is_empty() {
                            q = h.in_flight_notify.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        q.entries.front().map(|e| e.fence_val).unwrap_or(0)
                    };
                    if target > 0 {
                        let res = h.backend.fence_wait_cpu(h.fence, target, 100_000_000);
                        let lost = matches!(res, Err(larp_gpu_abi::BackendError::DeviceLost(_)));
                        if lost || h.hang_latch.lost_latched() {
                            h.dump_in_flight_summary(larp_gpu_abi::HangReason::DeviceLost);
                            tracing::error!(target, "host: gpu reaper stopping after device lost");
                            return;
                        }
                        if res.is_err() {
                            h.dump_in_flight_summary(larp_gpu_abi::HangReason::Error);
                        }
                        h.reap_in_flight();
                    }
                }
            });
    });
}

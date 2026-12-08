use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

use larp_gpu_abi::{
    AccelStructHandle, BackendResult, BufferId, CmdListHandle, CopyBufferRegion, DeviceCapabilities, DxgiFormat,
    FenceHandle, HeapId, HostBackend, ImageId, MemoryKind, MemoryPool, PipelineId, PlacedSubresourceFootprint,
    QueueKind, SwapchainHandle,
};

mod hang_report;
pub(crate) mod war_diag;
#[allow(unused_imports)]
pub(crate) use war_diag::{WarKind, WarSpace, note_war_title_write, note_war_write};

mod stats;
#[allow(unused_imports)]
pub use stats::*;

mod copy_plan;
#[allow(unused_imports)]
pub use copy_plan::*;

mod probes;
#[allow(unused_imports)]
pub use probes::*;

mod sync_cfg;
#[allow(unused_imports)]
pub use sync_cfg::*;

mod ring;
#[allow(unused_imports)]
pub use ring::*;

pub(crate) struct Host {
    backend: &'static dyn HostBackend,
    caps: DeviceCapabilities,
    retire_present_lag: u64,
    sync_config: SyncConfig,
    fence: FenceHandle,
    fence_value: AtomicU64,
    copy_fence: FenceHandle,
    copy_fence_value: AtomicU64,
    gfx_submitted_value: AtomicU64,
    gfx_waited_copy: AtomicU64,
    sparse_fence_value: AtomicU64,
    sparse_waited_by_copy: AtomicU64,
    tiles_sent: AtomicU64,
    tiles_waited: AtomicU64,
    present_seq: AtomicU64,
    swapchain: Mutex<Option<SwapchainState>>,
    retired_buffers: Mutex<VecDeque<(u64, u64, u64, BufferId)>>,
    retired_images: Mutex<VecDeque<(u64, u64, ImageId)>>,
    retired_heaps: Mutex<VecDeque<(u64, u64, u64, HeapId)>>,
    retired_pipelines: Mutex<VecDeque<(u64, u64, PipelineId)>>,
    retired_accel_structs: Mutex<VecDeque<(u64, u64, AccelStructHandle)>>,
    retired_cmd_lists: Mutex<VecDeque<(u64, CmdListHandle)>>,
    retired_copy_cmd_lists: Mutex<VecDeque<(u64, CmdListHandle)>>,
    retired_objects: Mutex<VecDeque<(u64, u64, Retired)>>,
    last_queue: Mutex<(Option<QueueKind>, bool)>,
    submit_lock: Mutex<()>,
    execute_lock: Mutex<()>,
    in_flight: Mutex<InFlightQueue>,
    in_flight_notify: Condvar,
    reap_lock: Mutex<()>,
    reaped_fence: AtomicU64,
    card_send_seq: AtomicU64,
    card_send_submitted: AtomicU64,
    card_ring: Mutex<Option<CardUploadRing>>,
    present_pool: Mutex<PresentPool>,
    hang_latch: larp_gpu_abi::HangLatch,
}

impl Host {
    fn create() -> Option<Self> {
        let backend = crate::backend::backend()?;
        let caps = backend.capabilities();
        let descriptor_slots = backend.descriptor_frame_count();
        let sync_config = resolve_sync_config(
            frame_latency_env(),
            Some(sync_mode()),
            descriptor_slots,
            capture_world_on(),
            sync_submit_on(),
        );
        let retire_present_lag = retire_present_lag(descriptor_slots);
        let fence = match backend.create_fence(0) {
            Ok(f) => f,
            Err(e) => {
                tracing::error!(error = %e, "host: failed to create timeline fence");
                return None;
            }
        };
        let copy_fence = match backend.create_fence(0) {
            Ok(f) => f,
            Err(e) => {
                backend.destroy_fence(fence);
                tracing::error!(error = %e, "host: failed to create copy timeline fence");
                return None;
            }
        };
        tracing::info!(
            descriptor_slots,
            frame_latency = sync_config.frame_latency,
            retire_present_lag,
            no_late_signal = sync_config.no_late_signal,
            sync_backs = sync_config.sync_backs,
            sync_mapped = sync_config.sync_mapped,
            "host: Linux frame pacing configured"
        );
        larp_shader::emit::set_host_max_wave(caps.max_wave_size.max(32));
        crate::pipeline::prepare_host();
        Some(Host {
            backend,
            caps,
            retire_present_lag,
            sync_config,
            fence,
            fence_value: AtomicU64::new(0),
            copy_fence,
            copy_fence_value: AtomicU64::new(0),
            gfx_submitted_value: AtomicU64::new(0),
            gfx_waited_copy: AtomicU64::new(0),
            sparse_fence_value: AtomicU64::new(0),
            sparse_waited_by_copy: AtomicU64::new(0),
            tiles_sent: AtomicU64::new(0),
            tiles_waited: AtomicU64::new(0),
            present_seq: AtomicU64::new(0),
            swapchain: Mutex::new(None),
            retired_buffers: Mutex::new(VecDeque::new()),
            retired_images: Mutex::new(VecDeque::new()),
            retired_heaps: Mutex::new(VecDeque::new()),
            retired_pipelines: Mutex::new(VecDeque::new()),
            retired_accel_structs: Mutex::new(VecDeque::new()),
            retired_cmd_lists: Mutex::new(VecDeque::new()),
            retired_copy_cmd_lists: Mutex::new(VecDeque::new()),
            retired_objects: Mutex::new(VecDeque::new()),
            last_queue: Mutex::new((None, false)),
            submit_lock: Mutex::new(()),
            execute_lock: Mutex::new(()),
            in_flight: Mutex::new(InFlightQueue::default()),
            in_flight_notify: Condvar::new(),
            reap_lock: Mutex::new(()),
            reaped_fence: AtomicU64::new(0),
            card_send_seq: AtomicU64::new(0),
            card_send_submitted: AtomicU64::new(0),
            card_ring: Mutex::new(None),
            present_pool: Mutex::new(PresentPool::default()),
            hang_latch: larp_gpu_abi::HangLatch::new(),
        })
    }

    pub(crate) fn backend(&self) -> &'static dyn HostBackend {
        self.backend
    }

    pub(crate) fn caps(&self) -> DeviceCapabilities {
        self.caps
    }

    pub(crate) fn is_amd(&self) -> bool {
        self.caps.is_amd
    }

    pub(crate) fn is_discrete_nvidia(&self) -> bool {
        self.caps.is_nvidia && self.adapter_memory() > 0
    }

    pub(crate) fn is_nvidia_blackwell(&self) -> bool {
        false
    }

    pub(crate) fn nvidia_driver_version(&self) -> Option<u32> {
        None
    }

    pub(crate) fn adapter_memory(&self) -> u64 {
        self.backend.video_memory_info().map_or(0, |info| info.local_budget)
    }

    pub(crate) fn mesh_shaders(&self) -> bool {
        self.caps.mesh_shaders
    }

    pub(crate) fn depth_bounds(&self) -> bool {
        self.caps.depth_bounds
    }

    fn retire_object(&self, obj: Retired) {
        let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        let v = self.fence_value.load(Ordering::Acquire).saturating_add(1);
        let copy_v = self.copy_fence_value.load(Ordering::Acquire);
        self.retired_objects.lock().unwrap_or_else(|e| e.into_inner()).push_back((v, copy_v, obj));
    }

    pub(crate) fn retire_buffer(&self, id: BufferId) {
        let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        let v = self.fence_value.load(Ordering::Acquire).saturating_add(1);
        let copy_v = self.copy_fence_value.load(Ordering::Acquire);
        let pf = self.present_seq.load(Ordering::Acquire).saturating_add(self.retire_present_lag);
        self.retired_buffers.lock().unwrap_or_else(|e| e.into_inner()).push_back((v, copy_v, pf, id));
    }

    pub(crate) fn retire_image(&self, id: ImageId) {
        let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        let v = self.fence_value.load(Ordering::Acquire).saturating_add(1);
        let pf = self.present_seq.load(Ordering::Acquire).saturating_add(self.retire_present_lag);
        self.retired_images.lock().unwrap_or_else(|e| e.into_inner()).push_back((v, pf, id));
    }

    pub(crate) fn retire_accel_struct(&self, handle: AccelStructHandle) {
        let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        let v = self.fence_value.load(Ordering::Acquire).saturating_add(1);
        let pf = self.present_seq.load(Ordering::Acquire).saturating_add(self.retire_present_lag);
        self.retired_accel_structs.lock().unwrap_or_else(|e| e.into_inner()).push_back((v, pf, handle));
    }

    pub(crate) fn retire_heap(&self, id: HeapId) {
        let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        let v = self.fence_value.load(Ordering::Acquire).saturating_add(1);
        let copy_v = self.copy_fence_value.load(Ordering::Acquire);
        let pf = self.present_seq.load(Ordering::Acquire).saturating_add(self.retire_present_lag);
        self.retired_heaps.lock().unwrap_or_else(|e| e.into_inner()).push_back((v, copy_v, pf, id));
    }

    pub(crate) fn retire_pipeline(&self, id: PipelineId) {
        let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        let v = self.fence_value.load(Ordering::Acquire).saturating_add(1);
        let pf = self.present_seq.load(Ordering::Acquire).saturating_add(self.retire_present_lag);
        self.retired_pipelines.lock().unwrap_or_else(|e| e.into_inner()).push_back((v, pf, id));
    }

}

mod reap;
#[allow(unused_imports)]
pub use reap::*;

mod submit;
#[allow(unused_imports)]
pub use submit::*;

mod copy_sends;
#[allow(unused_imports)]
pub use copy_sends::*;

mod copy_queue;
#[allow(unused_imports)]
pub use copy_queue::*;

mod side_sends;
#[allow(unused_imports)]
pub use side_sends::*;

mod execute;
#[allow(unused_imports)]
pub use execute::*;

mod present;
#[allow(unused_imports)]
pub use present::*;

mod device_memory;
#[allow(unused_imports)]
pub use device_memory::*;

static HOST: OnceLock<Option<Host>> = OnceLock::new();

pub(crate) fn host_if_initialized() -> Option<&'static Host> {
    HOST.get().and_then(Option::as_ref)
}

pub(crate) fn host() -> Option<&'static Host> {
    HOST.get_or_init(Host::create).as_ref()
}

enum LinuxStep {
    Copy(usize, usize, usize),
    Fill(usize, usize, usize),
    Refresh(Arc<crate::shadow::Shadow>, usize, usize, crate::askwhy::Ask),
    Exact(Arc<crate::shadow::Shadow>, usize, usize, crate::askwhy::Ask),
    GpuWrite(Arc<crate::shadow::Shadow>, usize, usize),
}

#[derive(Default)]
struct HeldDynSlots(Vec<(usize, u32)>);

impl Drop for HeldDynSlots {
    fn drop(&mut self) {
        for (heap, slot) in self.0.drain(..) {
            crate::descriptor::release_dynamic(heap, slot, 1);
        }
    }
}

fn intern_pipeline_name(name: &str) -> Arc<str> {
    static INTERN: OnceLock<std::sync::RwLock<FastSet<Arc<str>>>> = OnceLock::new();
    let set = INTERN.get_or_init(|| std::sync::RwLock::new(FastSet::default()));
    if let Some(existing) = set.read().unwrap_or_else(|e| e.into_inner()).get(name) {
        return Arc::clone(existing);
    }
    let mut guard = set.write().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = guard.get(name) {
        return Arc::clone(existing);
    }
    let arc: Arc<str> = Arc::from(name);
    if guard.len() < 16_384 {
        guard.insert(Arc::clone(&arc));
    }
    arc
}

#[derive(Default)]
struct LinuxDeferred {
    held: Vec<Box<dyn std::any::Any + Send>>,
    dyn_slots: HeldDynSlots,
    copies_held: FastMap<usize, Arc<crate::shadow::Shadow>>,
    open_objects: FastMap<usize, Arc<crate::bufobj::Object>>,
    first_uses: FastSet<usize>,
    refreshed: FastSet<(usize, usize, usize)>,
    textures_held: FastMap<usize, Arc<crate::resource::HostTexture>>,
    twins_held: FastMap<usize, Arc<crate::resource::Twin>>,
    wrote: FastMap<usize, Arc<crate::resource::HostTexture>>,
    use_class: FastMap<usize, bool>,
    readbacks: Vec<crate::copyback::readbacks::Writes>,
    texture_backs: Vec<crate::copyback::Back>,
    readback_backs: Vec<crate::copyback::readbacks::Back>,
    backs: Vec<(OwnedBuffer, usize, [usize; 3])>,
    writes: Vec<(usize, crate::queue::Written, usize)>,
    work: Vec<Box<dyn Fn() + Send + 'static>>,
    steps: Vec<LinuxStep>,
    entries: Vec<(Arc<crate::resource::HostTexture>, [u32; 6], u32)>,
    pipelines: Vec<Arc<str>>,
    pipeline_seen: FastSet<Arc<str>>,
    dump_targets: Vec<(ImageId, u32, u32, DxgiFormat, String)>,
    probe_targets: Vec<(ImageId, u32, u32, DxgiFormat, String)>,
    probe_buffers: Vec<(String, u64, u32, Option<(BufferId, u64)>, Vec<u8>)>,
    indirect_used: u64,
    indirect_budget_zeroed: bool,
}

impl LinuxDeferred {
    fn clear(&mut self) {
        self.held.reuse();
        let _ = std::mem::take(&mut self.dyn_slots);
        self.copies_held.reuse();
        self.open_objects.reuse();
        self.first_uses.reuse();
        self.refreshed.reuse();
        self.textures_held.reuse();
        self.twins_held.reuse();
        self.wrote.reuse();
        self.use_class.reuse();
        self.readbacks.reuse();
        self.texture_backs.reuse();
        self.readback_backs.reuse();
        self.backs.reuse();
        self.writes.reuse();
        self.work.reuse();
        self.steps.reuse();
        self.entries.reuse();
        self.pipelines.clear();
        self.pipeline_seen.clear();
        self.dump_targets.clear();
        self.probe_targets.clear();
        self.probe_buffers.clear();
        self.indirect_used = 0;
        self.indirect_budget_zeroed = false;
    }
}

#[derive(Default)]
struct LinuxIndirectScratch {
    buffer: Option<OwnedBuffer>,
    cap: u64,
}

fn zero_budget_src() -> Option<BufferId> {
    static ZERO: OnceLock<Option<OwnedBuffer>> = OnceLock::new();
    ZERO.get_or_init(|| {
        let (id, ptr) = host()?.upload_buffer(MemoryPool::Bind, 64)?;
        unsafe { std::ptr::write_bytes(ptr, 0, 64) };
        Some(OwnedBuffer::new(id))
    })
    .as_ref()
    .map(OwnedBuffer::id)
}

pub(crate) struct HostList {
    pub(crate) list: CmdListHandle,
    pub(crate) zones: crate::cardzones::OnList,
    queries: crate::query::OnList,
    id: AtomicU64,
    last_submit: AtomicU64,
    untouched: AtomicBool,
    ends_at_write: AtomicBool,
    pass_state: AtomicBool,
    pipelines_full: AtomicBool,
    repeat: AtomicU8,
    deferred: Mutex<LinuxDeferred>,
    indirect_budget: OnceLock<Option<OwnedBuffer>>,
    indirect_scratch: Mutex<LinuxIndirectScratch>,
    #[cfg(feature = "diagnostics")]
    barrier_marks: Mutex<crate::barriers::Marks>,
}

mod hostlist_ops;
#[allow(unused_imports)]
pub use hostlist_ops::*;

mod hostlist_twin;
#[allow(unused_imports)]
pub use hostlist_twin::*;

impl Drop for HostList {
    fn drop(&mut self) {
        self.wait_submitted();
        if let Some(b) = crate::backend::backend() {
            b.destroy_cmd_list(self.list);
        }
    }
}

#[cfg(test)]
mod linux_overlap_tests;

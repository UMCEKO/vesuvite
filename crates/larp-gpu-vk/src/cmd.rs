use std::collections::VecDeque;
use std::ffi::CString;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;
use larp_gpu_abi::{
    AccelStructCopyMode, AccelStructHandle, AccelStructInputs, BackendError, BackendResult,
    BarrierAccess, BarrierLayout, BarrierSync, Box3d, BufferBarrier, BufferId, CardComparePassDesc,
    CardFetchPassDesc, CmdListHandle, CmdSigHandle, CopyBufferRegion, DescHeapHandle, DsvDesc,
    DxgiFormat, FenceHandle, GlobalBarrier, ImageId, IndexBufferView, IndexStripCut,
    IndirectClampParams, IndirectKind, LegacyBarrier, MemoryKind, MemoryPool, PipelineId,
    PrimitiveTopology, PushConstantsCompute, PushConstantsGraphics, QueryKind, QueryPoolHandle,
    QueueKind, Rect, ResourceState, RtInstancesPassDesc, RtPostbuildInfoKind, RtTrianglesPassDesc,
    RtvDesc, TextureBarrier, TextureCopyLocation, VertexBufferView, Viewport,
};

use super::descriptors::DescriptorManager;
use super::device::VkDevice;
use super::handles::HandleTable;
use super::pipeline::{DynamicGraphicsState, PipelineBindingInfo, PipelineManager};
use super::prof::{GpuProfiler, StampKind};
use super::resource::{ResourceStore, VkImageEntry, dxgi_to_vk_format, vk_format_aspect};
use super::rt::RtManager;
use super::shaders::InternalShaders;
use super::timing::TimingManager;

const MAX_RECYCLED_CMD_POOLS: usize = 32;
const MAX_RECYCLED_INIT_POOLS: usize = 16;

const CLAMP_BIT_DRAW: u8 = 1;
const CLAMP_BIT_INDEXED: u8 = 2;
const CLAMP_BIT_DISPATCH: u8 = 4;
const CLAMP_BIT_MESH: u8 = 8;

fn clamp_indirect_mask() -> u8 {
    static MASK: OnceLock<u8> = OnceLock::new();
    *MASK.get_or_init(|| match std::env::var("LARP_CLAMP_INDIRECT").as_deref() {
        Ok("0" | "none") => 0,
        Ok("1" | "all") => 0xF,
        Ok("dispatch") => CLAMP_BIT_DISPATCH,
        Ok("draw") => CLAMP_BIT_DRAW | CLAMP_BIT_INDEXED,
        Ok("mesh") => CLAMP_BIT_MESH,
        Ok("no_mesh") => CLAMP_BIT_DRAW | CLAMP_BIT_INDEXED | CLAMP_BIT_DISPATCH,
        Ok("no_gfx") => CLAMP_BIT_DISPATCH,
        _ => CLAMP_BIT_DISPATCH,
    })
}

struct CmdListSlot {
    queue: QueueKind,
    pool: vk::CommandPool,
    buf: vk::CommandBuffer,
    is_open: bool,
    rendering_active: bool,
    active_render_extent: vk::Extent2D,
    active_render_layers: u32,
    render_targets: Vec<(ImageId, RtvDesc)>,
    depth_target: Option<(ImageId, DsvDesc)>,
    bound_gfx: Option<PipelineBindingInfo>,
    bound_gfx_handle: Option<PipelineId>,
    bound_compute: Option<PipelineBindingInfo>,
    bound_compute_handle: Option<PipelineId>,
    last_dyn_state: Option<DynamicGraphicsState>,
    primitive_restart_enabled: Option<bool>,
    bound_set0_gfx: vk::DescriptorSet,
    bound_set0_compute: vk::DescriptorSet,
    frame_set: Option<u8>,
    gfx_push: PushConstantsGraphics,
    compute_push: PushConstantsCompute,
    gfx_push_dirty: bool,
    compute_push_dirty: bool,
    vertex_buffers: Vec<VertexBufferView>,
    index_buffer: Option<IndexBufferView>,
    index_buffer_bound: bool,
    topology: u32,
    blend_constants: [f32; 4],
    stencil_ref: u32,
    depth_bounds: (f32, f32),
    dyn_defaults_dirty: bool,
    active_occlusion: Option<(vk::QueryPool, u32, vk::QueryControlFlags, bool)>,
    viewports: Vec<vk::Viewport>,
    scissors: Vec<vk::Rect2D>,
    vp_dirty: bool,
    scissor_dirty: bool,
    dispatch_scratch: Option<(BufferId, u64)>,
    dispatch_scratch_cursor: u64,
    dispatch_budget: Option<BufferId>,
    dispatch_budget_zeroed: bool,
    retired_buffers: Vec<BufferId>,
    written_queries: Vec<(QueryPoolHandle, u32)>,
    resolved_queries: Vec<(QueryPoolHandle, u32, u32, u64)>,
    last_submit: Option<(FenceHandle, u64)>,
    scratch_mem_barriers: Vec<vk::MemoryBarrier2<'static>>,
    scratch_img_barriers: Vec<vk::ImageMemoryBarrier2<'static>>,
    scratch_buf_barriers: Vec<vk::BufferMemoryBarrier2<'static>>,
    cmd_scope: Option<u32>,
    rp_scope: Option<(u32, u32, u32)>,
}

unsafe impl Send for CmdListSlot {}

impl CmdListSlot {
    fn invalidate_bindings(&mut self) {
        self.bound_gfx = None;
        self.bound_gfx_handle = None;
        self.bound_compute = None;
        self.bound_compute_handle = None;
        self.last_dyn_state = None;
        self.primitive_restart_enabled = None;
        self.bound_set0_gfx = vk::DescriptorSet::null();
        self.bound_set0_compute = vk::DescriptorSet::null();
        self.gfx_push_dirty = true;
        self.compute_push_dirty = true;
        self.vp_dirty = true;
        self.scissor_dirty = true;
        self.dyn_defaults_dirty = true;
    }

    fn reset_state(&mut self) {
        self.rendering_active = false;
        self.active_render_extent = vk::Extent2D::default();
        self.active_render_layers = 0;
        self.render_targets.clear();
        self.depth_target = None;
        self.gfx_push = PushConstantsGraphics::default();
        self.compute_push = PushConstantsCompute::default();
        self.vertex_buffers.clear();
        self.index_buffer = None;
        self.index_buffer_bound = false;
        self.topology = PrimitiveTopology::TRIANGLELIST.0;
        self.blend_constants = [0.0; 4];
        self.stencil_ref = 0;
        self.depth_bounds = (0.0, 1.0);
        self.active_occlusion = None;
        self.viewports.clear();
        self.scissors.clear();
        self.invalidate_bindings();
        self.vp_dirty = false;
        self.scissor_dirty = false;
        self.dyn_defaults_dirty = false;
        self.dispatch_budget_zeroed = false;
        self.written_queries.clear();
        self.resolved_queries.clear();
        self.cmd_scope = None;
        self.rp_scope = None;
    }

    fn note_rp_draw(&mut self) {
        if let Some((_, pso, draws)) = self.rp_scope.as_mut() {
            if *pso == 0 {
                *pso = self.bound_gfx_handle.map_or(0, |p| p.index());
            }
            *draws = draws.saturating_add(1);
        }
    }
}

struct RecycledCmdPool {
    pool: vk::CommandPool,
    buf: vk::CommandBuffer,
    dispatch_scratch: Option<(BufferId, u64)>,
    dispatch_budget: Option<BufferId>,
}

unsafe impl Send for RecycledCmdPool {}

struct DeferredCmdRetire {
    fence: FenceHandle,
    value: u64,
    queue: QueueKind,
    bundle: RecycledCmdPool,
    buffers: Vec<BufferId>,
}

unsafe impl Send for DeferredCmdRetire {}

struct CmdPoolCache {
    free: [Vec<RecycledCmdPool>; 3],
    deferred: VecDeque<DeferredCmdRetire>,
}

unsafe impl Send for CmdPoolCache {}

struct InitCmdState {
    fence: FenceHandle,
    next_seq: u64,
    fallback_fences: [FenceHandle; 3],
    fallback_seqs: [u64; 3],
    last_init_seq: u64,
    queue_synced: [u64; 3],
    in_flight: VecDeque<(u64, vk::CommandPool, vk::CommandBuffer)>,
    free: Vec<(vk::CommandPool, vk::CommandBuffer)>,
}

fn queue_index(queue: QueueKind) -> usize {
    match queue {
        QueueKind::Graphics => 0,
        QueueKind::Compute => 1,
        QueueKind::Copy => 2,
    }
}

fn queue_begin_label(queue: QueueKind) -> &'static str {
    match queue {
        QueueKind::Graphics => "cmd_begin(Graphics)",
        QueueKind::Compute => "cmd_begin(Compute)",
        QueueKind::Copy => "cmd_begin(Copy)",
    }
}

fn queue_end_label(queue: QueueKind) -> &'static str {
    match queue {
        QueueKind::Graphics => "cmd_end(Graphics)",
        QueueKind::Compute => "cmd_end(Compute)",
        QueueKind::Copy => "cmd_end(Copy)",
    }
}

fn viewports_eq(a: &[vk::Viewport], b: &[vk::Viewport]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(x, y)| {
            x.x.to_bits() == y.x.to_bits()
                && x.y.to_bits() == y.y.to_bits()
                && x.width.to_bits() == y.width.to_bits()
                && x.height.to_bits() == y.height.to_bits()
                && x.min_depth.to_bits() == y.min_depth.to_bits()
                && x.max_depth.to_bits() == y.max_depth.to_bits()
        })
}

fn blend_eq(a: [f32; 4], b: [f32; 4]) -> bool {
    a[0].to_bits() == b[0].to_bits()
        && a[1].to_bits() == b[1].to_bits()
        && a[2].to_bits() == b[2].to_bits()
        && a[3].to_bits() == b[3].to_bits()
}

pub struct CmdManager {
    device: Arc<VkDevice>,
    resources: Arc<ResourceStore>,
    descriptors: Arc<DescriptorManager>,
    pipelines: Arc<PipelineManager>,
    rt: Arc<RtManager>,
    shaders: Arc<InternalShaders>,
    timing: Arc<TimingManager>,
    prof: Arc<GpuProfiler>,
    lists: HandleTable<Arc<Mutex<CmdListSlot>>>,
    pool_cache: Mutex<CmdPoolCache>,
    init_state: Mutex<InitCmdState>,
    max_framebuffer_width: u32,
    max_framebuffer_height: u32,
    max_framebuffer_layers: u32,
    warn_budget: AtomicU32,
}

unsafe impl Send for CmdManager {}
unsafe impl Sync for CmdManager {}

fn vk_err(context: &str, err: vk::Result) -> BackendError {
    BackendError::Driver {
        code: i64::from(err.as_raw()),
        message: format!("{context}: {err:?}"),
    }
}

fn cmd_parts(h: CmdListHandle) -> (u32, u32) {
    (h.index(), h.generation())
}

fn as_bytes<T: Copy>(val: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), size_of::<T>()) }
}

impl CmdManager {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: Arc<VkDevice>,
        resources: Arc<ResourceStore>,
        descriptors: Arc<DescriptorManager>,
        pipelines: Arc<PipelineManager>,
        rt: Arc<RtManager>,
        shaders: Arc<InternalShaders>,
        timing: Arc<TimingManager>,
        prof: Arc<GpuProfiler>,
    ) -> BackendResult<Self> {
        let init_fence = device.create_fence(0)?;
        let mut fallback_fences = [FenceHandle::from_parts(0, 0); 3];
        for (i, slot) in fallback_fences.iter_mut().enumerate() {
            match device.create_fence(0) {
                Ok(f) => *slot = f,
                Err(err) => {
                    for prev in &fallback_fences[..i] {
                        device.destroy_fence(*prev);
                    }
                    device.destroy_fence(init_fence);
                    return Err(err);
                }
            }
        }
        let limits = unsafe {
            device
                .instance
                .instance
                .get_physical_device_properties(device.instance.physical_device)
                .limits
        };
        Ok(Self {
            device,
            resources,
            descriptors,
            pipelines,
            rt,
            shaders,
            timing,
            prof,
            lists: HandleTable::new(),
            pool_cache: Mutex::new(CmdPoolCache {
                free: [Vec::new(), Vec::new(), Vec::new()],
                deferred: VecDeque::new(),
            }),
            init_state: Mutex::new(InitCmdState {
                fence: init_fence,
                next_seq: 1,
                fallback_fences,
                fallback_seqs: [1; 3],
                last_init_seq: 0,
                queue_synced: [0; 3],
                in_flight: VecDeque::new(),
                free: Vec::new(),
            }),
            max_framebuffer_width: limits.max_framebuffer_width.max(1),
            max_framebuffer_height: limits.max_framebuffer_height.max(1),
            max_framebuffer_layers: limits.max_framebuffer_layers.max(1),
            warn_budget: AtomicU32::new(16),
        })
    }

    fn warn_limited(&self, msg: impl std::fmt::Display) {
        if self
            .warn_budget
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .is_ok()
        {
            tracing::warn!(target: "larp_gpu_vk::cmd", "{msg}");
        }
    }

    fn get_slot(&self, cmd: CmdListHandle) -> Option<Arc<Mutex<CmdListSlot>>> {
        self.lists.get(cmd, cmd_parts)
    }

    fn emit_slot_breadcrumb(&self, slot: &CmdListSlot, label: &str) {
        // Breadcrumb buffer is EXCLUSIVE; skip vkCmdFillBuffer on a dedicated transfer queue family.
        let skip_fill = slot.rendering_active
            || (slot.queue == QueueKind::Copy && self.device.has_dedicated_copy_queue());
        self.device.emit_breadcrumb(slot.buf, skip_fill, label);
    }

    fn forbid_dedicated_copy_image_op(&self, queue: QueueKind, op: &str) -> bool {
        let forbidden = queue == QueueKind::Copy && self.device.has_dedicated_copy_queue();
        debug_assert!(
            !forbidden,
            "{op} on dedicated QueueKind::Copy violates SHARING_MODE_EXCLUSIVE image ownership"
        );
        if forbidden {
            self.warn_limited(format_args!(
                "skipping {op} on dedicated QueueKind::Copy: images are SHARING_MODE_EXCLUSIVE to graphics family"
            ));
        }
        forbidden
    }

    fn pin_set0(&self, slot: &mut CmdListSlot) -> vk::DescriptorSet {
        if let Some(idx) = slot.frame_set {
            self.descriptors.set_for_index(idx)
        } else {
            let (idx, set0) = self.descriptors.pin_current_set();
            slot.frame_set = Some(idx);
            set0
        }
    }

    fn is_submit_in_flight(&self, submit: Option<(FenceHandle, u64)>) -> bool {
        let Some((fence, value)) = submit else {
            return false;
        };
        if self.device.diag.is_device_lost() {
            return false;
        }
        self.device
            .fence_value_raw(fence)
            .is_some_and(|cur| cur < value)
    }

    fn destroy_pool_bundle(&self, bundle: RecycledCmdPool) {
        if let Some((buf_id, _)) = bundle.dispatch_scratch {
            self.resources.destroy_buffer(buf_id);
        }
        if let Some(buf_id) = bundle.dispatch_budget {
            self.resources.destroy_buffer(buf_id);
        }
        unsafe {
            self.device.raw.destroy_command_pool(bundle.pool, None);
        }
    }

    fn reap_deferred_retires(&self) {
        let mut pending = {
            let mut cache = self.pool_cache.lock().unwrap_or_else(|e| e.into_inner());
            if cache.deferred.is_empty() {
                return;
            }
            std::mem::take(&mut cache.deferred)
        };
        let lost = self.device.diag.is_device_lost();
        let mut fence_vals: Vec<(FenceHandle, Option<u64>)> = Vec::new();
        let mut ready = Vec::new();
        let mut keep = VecDeque::new();
        while let Some(item) = pending.pop_front() {
            let in_flight = if lost {
                false
            } else {
                let cur = if let Some(&(_, v)) = fence_vals.iter().find(|(f, _)| *f == item.fence) {
                    v
                } else {
                    let v = self.device.fence_value_raw(item.fence);
                    fence_vals.push((item.fence, v));
                    v
                };
                cur.is_some_and(|v| v < item.value)
            };
            if in_flight {
                keep.push_back(item);
            } else {
                ready.push(item);
            }
        }
        if !keep.is_empty() {
            let mut cache = self.pool_cache.lock().unwrap_or_else(|e| e.into_inner());
            if cache.deferred.is_empty() {
                cache.deferred = keep;
            } else {
                while let Some(item) = keep.pop_back() {
                    cache.deferred.push_front(item);
                }
            }
        }
        if ready.is_empty() {
            return;
        }
        for item in &mut ready {
            for buf_id in item.buffers.drain(..) {
                self.resources.destroy_buffer(buf_id);
            }
        }
        let mut overflow = Vec::new();
        {
            let mut cache = self.pool_cache.lock().unwrap_or_else(|e| e.into_inner());
            for item in ready {
                let bucket = &mut cache.free[queue_index(item.queue)];
                if bucket.len() < MAX_RECYCLED_CMD_POOLS {
                    bucket.push(item.bundle);
                } else {
                    overflow.push(item.bundle);
                }
            }
        }
        for bundle in overflow {
            self.destroy_pool_bundle(bundle);
        }
    }

    fn acquire_cmd_pool(&self, queue: QueueKind) -> BackendResult<RecycledCmdPool> {
        let cached = {
            let mut cache = self.pool_cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.free[queue_index(queue)].pop()
        };
        if let Some(bundle) = cached {
            if let Err(e) = unsafe {
                self.device
                    .raw
                    .reset_command_pool(bundle.pool, vk::CommandPoolResetFlags::empty())
            } {
                self.destroy_pool_bundle(bundle);
                return Err(vk_err("reset_command_pool", e));
            }
            return Ok(bundle);
        }
        let family = self.device.queue(queue).family;
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { self.device.raw.create_command_pool(&pool_info, None) }
            .map_err(|e| vk_err("create_command_pool", e))?;
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let buf = match unsafe { self.device.raw.allocate_command_buffers(&alloc_info) } {
            Ok(bufs) => bufs[0],
            Err(e) => {
                unsafe { self.device.raw.destroy_command_pool(pool, None) };
                return Err(vk_err("allocate_command_buffers", e));
            }
        };
        Ok(RecycledCmdPool {
            pool,
            buf,
            dispatch_scratch: None,
            dispatch_budget: None,
        })
    }

    fn recycle_or_destroy_pool(&self, queue: QueueKind, bundle: RecycledCmdPool) {
        let overflow = {
            let mut cache = self.pool_cache.lock().unwrap_or_else(|e| e.into_inner());
            let bucket = &mut cache.free[queue_index(queue)];
            if bucket.len() < MAX_RECYCLED_CMD_POOLS {
                bucket.push(bundle);
                None
            } else {
                Some(bundle)
            }
        };
        if let Some(old) = overflow {
            self.destroy_pool_bundle(old);
        }
    }

    fn mark_lists_submitted(
        &self,
        lists: &[CmdListHandle],
        signals: &[(FenceHandle, u64)],
        fallback_sig: Option<(FenceHandle, u64)>,
    ) {
        let sig = signals.last().copied().or(fallback_sig);
        for &h in lists {
            if let Some(slot_arc) = self.get_slot(h) {
                let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(s) = sig {
                    slot.last_submit = Some(s);
                }
                if let Some(idx) = slot.frame_set.take() {
                    self.descriptors.release_pinned_set(idx, sig);
                }
                if !slot.written_queries.is_empty() || !slot.resolved_queries.is_empty() {
                    let written = std::mem::take(&mut slot.written_queries);
                    let resolved = std::mem::take(&mut slot.resolved_queries);
                    self.timing.mark_queries_submitted(&written, &resolved, sig);
                }
            }
        }
    }

    pub fn create_cmd_list(
        &self,
        queue: QueueKind,
        initially_open: bool,
    ) -> BackendResult<CmdListHandle> {
        let bundle = self.acquire_cmd_pool(queue)?;
        if initially_open {
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            if let Err(e) = unsafe { self.device.raw.begin_command_buffer(bundle.buf, &begin) } {
                self.recycle_or_destroy_pool(queue, bundle);
                return Err(vk_err("begin_command_buffer", e));
            }
        }
        let mut slot = CmdListSlot {
            queue,
            pool: bundle.pool,
            buf: bundle.buf,
            is_open: initially_open,
            rendering_active: false,
            active_render_extent: vk::Extent2D::default(),
            active_render_layers: 0,
            render_targets: Vec::with_capacity(8),
            depth_target: None,
            bound_gfx: None,
            bound_gfx_handle: None,
            bound_compute: None,
            bound_compute_handle: None,
            last_dyn_state: None,
            primitive_restart_enabled: None,
            bound_set0_gfx: vk::DescriptorSet::null(),
            bound_set0_compute: vk::DescriptorSet::null(),
            frame_set: None,
            gfx_push: PushConstantsGraphics::default(),
            compute_push: PushConstantsCompute::default(),
            gfx_push_dirty: true,
            compute_push_dirty: true,
            vertex_buffers: Vec::new(),
            index_buffer: None,
            index_buffer_bound: false,
            topology: PrimitiveTopology::TRIANGLELIST.0,
            blend_constants: [0.0; 4],
            stencil_ref: 0,
            depth_bounds: (0.0, 1.0),
            dyn_defaults_dirty: false,
            active_occlusion: None,
            viewports: Vec::new(),
            scissors: Vec::new(),
            vp_dirty: false,
            scissor_dirty: false,
            dispatch_scratch: bundle.dispatch_scratch,
            dispatch_scratch_cursor: 0,
            dispatch_budget: bundle.dispatch_budget,
            dispatch_budget_zeroed: false,
            retired_buffers: Vec::new(),
            written_queries: Vec::new(),
            resolved_queries: Vec::new(),
            last_submit: None,
            scratch_mem_barriers: Vec::new(),
            scratch_img_barriers: Vec::new(),
            scratch_buf_barriers: Vec::new(),
            cmd_scope: None,
            rp_scope: None,
        };
        if initially_open {
            self.emit_graphics_defaults(&mut slot);
            self.emit_slot_breadcrumb(&slot, queue_begin_label(slot.queue));
            crate::prof::inc_cmd_bufs();
            slot.cmd_scope = self.prof.begin_cmdbuf_scope(slot.buf, slot.queue);
        }
        Ok(self
            .lists
            .insert(CmdListHandle::from_parts, Arc::new(Mutex::new(slot))))
    }

    fn apply_dynamic_graphics_state(&self, slot: &mut CmdListSlot, state: DynamicGraphicsState) {
        if slot.last_dyn_state == Some(state) {
            return;
        }
        let raw = &self.device.raw;
        let prev = slot.last_dyn_state;
        unsafe {
            if prev.is_none_or(|p| p.cull_mode != state.cull_mode) {
                raw.cmd_set_cull_mode(slot.buf, state.cull_mode);
            }
            if prev.is_none_or(|p| p.front_face != state.front_face) {
                raw.cmd_set_front_face(slot.buf, state.front_face);
            }
            if prev.is_none_or(|p| p.depth_bias_enable != state.depth_bias_enable) {
                raw.cmd_set_depth_bias_enable(slot.buf, state.depth_bias_enable);
            }
            if prev.is_none_or(|p| {
                p.depth_bias_constant != state.depth_bias_constant
                    || p.depth_bias_clamp != state.depth_bias_clamp
                    || p.depth_bias_slope != state.depth_bias_slope
            }) {
                raw.cmd_set_depth_bias(
                    slot.buf,
                    state.depth_bias_constant,
                    state.depth_bias_clamp,
                    state.depth_bias_slope,
                );
            }
            if prev.is_none_or(|p| p.depth_test_enable != state.depth_test_enable) {
                raw.cmd_set_depth_test_enable(slot.buf, state.depth_test_enable);
            }
            if prev.is_none_or(|p| p.depth_write_enable != state.depth_write_enable) {
                raw.cmd_set_depth_write_enable(slot.buf, state.depth_write_enable);
            }
            if prev.is_none_or(|p| p.depth_compare_op != state.depth_compare_op) {
                raw.cmd_set_depth_compare_op(slot.buf, state.depth_compare_op);
            }
            if self.device.caps.depth_bounds
                && prev.is_none_or(|p| p.depth_bounds_test_enable != state.depth_bounds_test_enable)
            {
                raw.cmd_set_depth_bounds_test_enable(slot.buf, state.depth_bounds_test_enable);
            }
            if prev.is_none_or(|p| p.stencil_test_enable != state.stencil_test_enable) {
                raw.cmd_set_stencil_test_enable(slot.buf, state.stencil_test_enable);
            }
            if prev.is_none_or(|p| p.stencil_front != state.stencil_front) {
                raw.cmd_set_stencil_op(
                    slot.buf,
                    vk::StencilFaceFlags::FRONT,
                    state.stencil_front.fail_op,
                    state.stencil_front.pass_op,
                    state.stencil_front.depth_fail_op,
                    state.stencil_front.compare_op,
                );
            }
            if prev.is_none_or(|p| p.stencil_back != state.stencil_back) {
                raw.cmd_set_stencil_op(
                    slot.buf,
                    vk::StencilFaceFlags::BACK,
                    state.stencil_back.fail_op,
                    state.stencil_back.pass_op,
                    state.stencil_back.depth_fail_op,
                    state.stencil_back.compare_op,
                );
            }
            if prev.is_none_or(|p| p.stencil_compare_mask != state.stencil_compare_mask) {
                raw.cmd_set_stencil_compare_mask(
                    slot.buf,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    state.stencil_compare_mask,
                );
            }
            if prev.is_none_or(|p| p.stencil_write_mask != state.stencil_write_mask) {
                raw.cmd_set_stencil_write_mask(
                    slot.buf,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    state.stencil_write_mask,
                );
            }
        }
        slot.last_dyn_state = Some(state);
    }

    fn emit_graphics_defaults(&self, slot: &mut CmdListSlot) {
        if slot.queue != QueueKind::Graphics {
            return;
        }
        unsafe {
            self.device
                .raw
                .cmd_set_blend_constants(slot.buf, &[0.0, 0.0, 0.0, 0.0]);
            self.device.raw.cmd_set_stencil_reference(
                slot.buf,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                0,
            );
            if self.device.caps.depth_bounds {
                self.device.raw.cmd_set_depth_bounds(slot.buf, 0.0, 1.0);
            }
            self.device
                .raw
                .cmd_set_primitive_topology(slot.buf, vk::PrimitiveTopology::TRIANGLE_LIST);
            self.device
                .raw
                .cmd_set_primitive_restart_enable(slot.buf, false);
        }
        slot.primitive_restart_enabled = Some(false);
        self.apply_dynamic_graphics_state(slot, DynamicGraphicsState::default());
    }

    pub fn open_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
        let slot_arc = self
            .get_slot(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(idx) = slot.frame_set.take() {
            self.descriptors.release_pinned_set(idx, None);
        }
        if !slot.written_queries.is_empty() {
            let written = std::mem::take(&mut slot.written_queries);
            self.timing.cancel_written(&written);
        }
        if !slot.resolved_queries.is_empty() {
            let resolved = std::mem::take(&mut slot.resolved_queries);
            self.timing.cancel_resolved(&resolved);
        }
        if self.is_submit_in_flight(slot.last_submit) {
            let new_bundle = self.acquire_cmd_pool(slot.queue)?;
            let buffers: Vec<BufferId> = slot.retired_buffers.drain(..).collect();
            let old_bundle = RecycledCmdPool {
                pool: std::mem::replace(&mut slot.pool, new_bundle.pool),
                buf: std::mem::replace(&mut slot.buf, new_bundle.buf),
                dispatch_scratch: std::mem::replace(
                    &mut slot.dispatch_scratch,
                    new_bundle.dispatch_scratch,
                ),
                dispatch_budget: std::mem::replace(
                    &mut slot.dispatch_budget,
                    new_bundle.dispatch_budget,
                ),
            };
            if let Some((fence, value)) = slot.last_submit.take() {
                self.pool_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .deferred
                    .push_back(DeferredCmdRetire {
                        fence,
                        value,
                        queue: slot.queue,
                        bundle: old_bundle,
                        buffers,
                    });
            } else {
                for buf_id in buffers {
                    self.resources.destroy_buffer(buf_id);
                }
                self.recycle_or_destroy_pool(slot.queue, old_bundle);
            }
            slot.dispatch_scratch_cursor = 0;
        } else {
            for old_buf in slot.retired_buffers.drain(..) {
                self.resources.destroy_buffer(old_buf);
            }
            slot.dispatch_scratch_cursor = 0;
            slot.last_submit = None;
            unsafe {
                self.device
                    .raw
                    .reset_command_pool(slot.pool, vk::CommandPoolResetFlags::empty())
                    .map_err(|e| vk_err("reset_command_pool", e))?;
            }
        }
        unsafe {
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .raw
                .begin_command_buffer(slot.buf, &begin)
                .map_err(|e| vk_err("begin_command_buffer", e))?;
        }
        slot.reset_state();
        slot.is_open = true;
        self.emit_graphics_defaults(&mut slot);
        self.emit_slot_breadcrumb(&slot, queue_begin_label(slot.queue));
        crate::prof::inc_cmd_bufs();
        slot.cmd_scope = self.prof.begin_cmdbuf_scope(slot.buf, slot.queue);
        Ok(())
    }

    pub fn close_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
        let slot_arc = self
            .get_slot(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if !slot.is_open {
            return Ok(());
        }
        self.end_rendering_slot(&mut slot);
        self.emit_slot_breadcrumb(&slot, queue_end_label(slot.queue));
        if let Some(q_start) = slot.cmd_scope.take() {
            self.prof
                .end_cmdbuf_scope(slot.buf, slot.queue, Some(q_start));
        }
        unsafe {
            self.device
                .raw
                .end_command_buffer(slot.buf)
                .map_err(|e| vk_err("end_command_buffer", e))?;
        }
        slot.is_open = false;
        Ok(())
    }

    pub fn destroy_cmd_list(&self, cmd: CmdListHandle) {
        if let Some(slot_arc) = self.lists.remove(cmd, cmd_parts) {
            let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(idx) = slot.frame_set.take() {
                self.descriptors.release_pinned_set(idx, None);
            }
            if !slot.written_queries.is_empty() {
                let written = std::mem::take(&mut slot.written_queries);
                self.timing.cancel_written(&written);
            }
            if !slot.resolved_queries.is_empty() {
                let resolved = std::mem::take(&mut slot.resolved_queries);
                self.timing.cancel_resolved(&resolved);
            }
            slot.cmd_scope = None;
            slot.rp_scope = None;
            let bundle = RecycledCmdPool {
                pool: slot.pool,
                buf: slot.buf,
                dispatch_scratch: slot.dispatch_scratch.take(),
                dispatch_budget: slot.dispatch_budget.take(),
            };
            if self.is_submit_in_flight(slot.last_submit) {
                let buffers: Vec<BufferId> = slot.retired_buffers.drain(..).collect();
                if let Some((fence, value)) = slot.last_submit.take() {
                    self.pool_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .deferred
                        .push_back(DeferredCmdRetire {
                            fence,
                            value,
                            queue: slot.queue,
                            bundle,
                            buffers,
                        });
                } else {
                    for buf_id in buffers {
                        self.resources.destroy_buffer(buf_id);
                    }
                    self.recycle_or_destroy_pool(slot.queue, bundle);
                }
            } else {
                for old_buf in slot.retired_buffers.drain(..) {
                    self.resources.destroy_buffer(old_buf);
                }
                self.recycle_or_destroy_pool(slot.queue, bundle);
            }
        }
    }

    pub fn raw_cmd_buf(&self, cmd: CmdListHandle) -> Option<vk::CommandBuffer> {
        let slot_arc = self.get_slot(cmd)?;
        let slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        Some(slot.buf)
    }

    pub fn dispatch_scratch_buffers(
        &self,
        cmd: CmdListHandle,
    ) -> Option<(Option<BufferId>, Option<BufferId>)> {
        let slot_arc = self.get_slot(cmd)?;
        let slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        Some((
            slot.dispatch_scratch.map(|(id, _)| id),
            slot.dispatch_budget,
        ))
    }

    pub fn end_rendering_and_invalidate(&self, cmd: CmdListHandle) {
        if let Some(slot_arc) = self.get_slot(cmd) {
            let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
            self.end_rendering_slot(&mut slot);
            slot.invalidate_bindings();
        }
    }

    pub fn queue_submit(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
    ) -> BackendResult<()> {
        self.queue_submit_synced(queue, lists, waits, signals, &[], None)
    }

    pub fn queue_submit_synced(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
        bin_waits: &[(vk::Semaphore, vk::PipelineStageFlags2)],
        extra_signal: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        self.reap_deferred_retires();
        const INLINE_LISTS: usize = 16;
        let mut raw_stack = [vk::CommandBuffer::null(); INLINE_LISTS];
        let mut raw_heap = Vec::new();
        let mut pinned_mask = 0u32;
        if lists.len() > INLINE_LISTS {
            raw_heap.reserve(lists.len());
            for &h in lists {
                let slot_arc = self
                    .get_slot(h)
                    .ok_or(BackendError::InvalidHandle("cmd_list"))?;
                let slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(idx) = slot.frame_set {
                    pinned_mask |= 1u32 << (idx & 31);
                }
                raw_heap.push(slot.buf);
            }
        } else {
            for (i, &h) in lists.iter().enumerate() {
                let slot_arc = self
                    .get_slot(h)
                    .ok_or(BackendError::InvalidHandle("cmd_list"))?;
                let slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(idx) = slot.frame_set {
                    pinned_mask |= 1u32 << (idx & 31);
                }
                raw_stack[i] = slot.buf;
            }
        }
        while pinned_mask != 0 {
            let idx = pinned_mask.trailing_zeros() as u8;
            pinned_mask &= pinned_mask - 1;
            self.descriptors.sync_pinned_set_before_submit(&self.device, idx)?;
        }
        let raw_bufs: &[vk::CommandBuffer] = if lists.len() > INLINE_LISTS {
            raw_heap.as_slice()
        } else {
            &raw_stack[..lists.len()]
        };
        if raw_bufs.is_empty() {
            let mut eff_sig_stack = [(FenceHandle::from_parts(0, 0), 0u64); INLINE_LISTS];
            let mut eff_sig_heap = Vec::new();
            let eff_signals: &[(FenceHandle, u64)] = if let Some(extra) = extra_signal {
                if signals.len() < INLINE_LISTS {
                    eff_sig_stack[..signals.len()].copy_from_slice(signals);
                    eff_sig_stack[signals.len()] = extra;
                    &eff_sig_stack[..=signals.len()]
                } else {
                    eff_sig_heap.reserve(signals.len() + 1);
                    eff_sig_heap.extend_from_slice(signals);
                    eff_sig_heap.push(extra);
                    eff_sig_heap.as_slice()
                }
            } else {
                signals
            };
            self.device.diag.record_submit();
            return self
                .device
                .queue_submit_raw(queue, raw_bufs, waits, eff_signals, bin_waits, &[]);
        }
        let mut fallback_sig = extra_signal;
        let res = {
            let mut state = self.init_state.lock().unwrap_or_else(|e| e.into_inner());
            let q_idx = queue_index(queue);
            let used_internal = signals.is_empty() && extra_signal.is_none();
            let auto_sig = if used_internal {
                let s = (state.fallback_fences[q_idx], state.fallback_seqs[q_idx]);
                fallback_sig = Some(s);
                Some(s)
            } else {
                extra_signal
            };
            let mut eff_sig_stack = [(FenceHandle::from_parts(0, 0), 0u64); INLINE_LISTS];
            let mut eff_sig_heap = Vec::new();
            let eff_signals: &[(FenceHandle, u64)] = if let Some(extra) = auto_sig {
                if signals.len() < INLINE_LISTS {
                    eff_sig_stack[..signals.len()].copy_from_slice(signals);
                    eff_sig_stack[signals.len()] = extra;
                    &eff_sig_stack[..=signals.len()]
                } else {
                    eff_sig_heap.reserve(signals.len() + 1);
                    eff_sig_heap.extend_from_slice(signals);
                    eff_sig_heap.push(extra);
                    eff_sig_heap.as_slice()
                }
            } else {
                signals
            };
            let (pending_imgs, pending_bufs) = self.resources.drain_pending_inits();
            let r = if pending_imgs.is_empty() && pending_bufs.is_empty() {
                if state.last_init_seq > state.queue_synced[q_idx] {
                    let wait_seq = state.last_init_seq;
                    let mut wait_stack = [(FenceHandle::from_parts(0, 0), 0u64); INLINE_LISTS];
                    let mut wait_heap = Vec::new();
                    let all_waits: &[(FenceHandle, u64)] = if waits.len() < INLINE_LISTS {
                        wait_stack[..waits.len()].copy_from_slice(waits);
                        wait_stack[waits.len()] = (state.fence, wait_seq);
                        &wait_stack[..=waits.len()]
                    } else {
                        wait_heap.reserve(waits.len() + 1);
                        wait_heap.extend_from_slice(waits);
                        wait_heap.push((state.fence, wait_seq));
                        wait_heap.as_slice()
                    };
                    self.device.diag.record_submit();
                    let r = self
                        .device
                        .queue_submit_raw(queue, raw_bufs, all_waits, eff_signals, bin_waits, &[]);
                    if r.is_ok() {
                        state.queue_synced[q_idx] = wait_seq;
                    }
                    r
                } else {
                    self.device.diag.record_submit();
                    self.device
                        .queue_submit_raw(queue, raw_bufs, waits, eff_signals, bin_waits, &[])
                }
            } else {
                let completed = self.device.fence_completed_value(state.fence);
                while let Some(&(seq, pool, buf)) = state.in_flight.front() {
                    if seq <= completed {
                        state.in_flight.pop_front();
                        if state.free.len() < MAX_RECYCLED_INIT_POOLS {
                            state.free.push((pool, buf));
                        } else {
                            unsafe {
                                self.device.raw.destroy_command_pool(pool, None);
                            }
                        }
                    } else {
                        break;
                    }
                }
                let (pool, init_buf) = if let Some((pool, buf)) = state.free.pop() {
                    unsafe {
                        self.device
                            .raw
                            .reset_command_pool(pool, vk::CommandPoolResetFlags::empty())
                            .map_err(|e| vk_err("reset_command_pool(init)", e))?;
                    }
                    (pool, buf)
                } else {
                    let family = self.device.queue(QueueKind::Graphics).family;
                    let pool_info = vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
                    let pool = unsafe { self.device.raw.create_command_pool(&pool_info, None) }
                        .map_err(|e| vk_err("create_command_pool(init)", e))?;
                    let alloc_info = vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1);
                    let buf = match unsafe { self.device.raw.allocate_command_buffers(&alloc_info) }
                    {
                        Ok(bufs) => bufs[0],
                        Err(e) => {
                            unsafe { self.device.raw.destroy_command_pool(pool, None) };
                            return Err(vk_err("allocate_command_buffers(init)", e));
                        }
                    };
                    (pool, buf)
                };
                if let Err(e) = self.record_init_cmd_buf(init_buf, &pending_imgs, &pending_bufs) {
                    state.free.push((pool, init_buf));
                    return Err(e);
                }
                let seq = state.next_seq;
                let gfx_q = self.device.queue(QueueKind::Graphics);
                let cur_q = self.device.queue(queue);
                let same_as_gfx = queue == QueueKind::Graphics
                    || (cur_q.family == gfx_q.family && cur_q.index == gfx_q.index);
                if same_as_gfx {
                    let mut buf_stack = [vk::CommandBuffer::null(); INLINE_LISTS];
                    let mut buf_heap = Vec::new();
                    let submit_bufs: &[vk::CommandBuffer] = if raw_bufs.len() < INLINE_LISTS {
                        buf_stack[0] = init_buf;
                        buf_stack[1..=raw_bufs.len()].copy_from_slice(raw_bufs);
                        &buf_stack[..=raw_bufs.len()]
                    } else {
                        buf_heap.reserve(raw_bufs.len() + 1);
                        buf_heap.push(init_buf);
                        buf_heap.extend_from_slice(raw_bufs);
                        buf_heap.as_slice()
                    };
                    let mut sig_stack = [(FenceHandle::from_parts(0, 0), 0u64); INLINE_LISTS];
                    let mut sig_heap = Vec::new();
                    let all_signals: &[(FenceHandle, u64)] = if eff_signals.len() < INLINE_LISTS {
                        sig_stack[..eff_signals.len()].copy_from_slice(eff_signals);
                        sig_stack[eff_signals.len()] = (state.fence, seq);
                        &sig_stack[..=eff_signals.len()]
                    } else {
                        sig_heap.reserve(eff_signals.len() + 1);
                        sig_heap.extend_from_slice(eff_signals);
                        sig_heap.push((state.fence, seq));
                        sig_heap.as_slice()
                    };
                    self.device.diag.record_submit();
                    let r = self.device.queue_submit_raw(
                        QueueKind::Graphics,
                        submit_bufs,
                        waits,
                        all_signals,
                        bin_waits,
                        &[],
                    );
                    if r.is_ok() {
                        state.next_seq += 1;
                        state.last_init_seq = seq;
                        state.queue_synced[0] = seq;
                        state.queue_synced[q_idx] = seq;
                        state.in_flight.push_back((seq, pool, init_buf));
                    } else {
                        state.free.push((pool, init_buf));
                    }
                    r
                } else {
                    let init_signals = [(state.fence, seq)];
                    if let Err(e) = self.device.queue_submit_raw(
                        QueueKind::Graphics,
                        &[init_buf],
                        &[],
                        &init_signals,
                        &[],
                        &[],
                    ) {
                        state.free.push((pool, init_buf));
                        return Err(e);
                    }
                    state.next_seq += 1;
                    state.last_init_seq = seq;
                    state.queue_synced[0] = seq;
                    state.in_flight.push_back((seq, pool, init_buf));
                    let mut wait_stack = [(FenceHandle::from_parts(0, 0), 0u64); INLINE_LISTS];
                    let mut wait_heap = Vec::new();
                    let all_waits: &[(FenceHandle, u64)] = if waits.len() < INLINE_LISTS {
                        wait_stack[..waits.len()].copy_from_slice(waits);
                        wait_stack[waits.len()] = (state.fence, seq);
                        &wait_stack[..=waits.len()]
                    } else {
                        wait_heap.reserve(waits.len() + 1);
                        wait_heap.extend_from_slice(waits);
                        wait_heap.push((state.fence, seq));
                        wait_heap.as_slice()
                    };
                    self.device.diag.record_submit();
                    let r = self
                        .device
                        .queue_submit_raw(queue, raw_bufs, all_waits, eff_signals, bin_waits, &[]);
                    if r.is_ok() {
                        state.queue_synced[q_idx] = seq;
                    }
                    r
                }
            };
            if r.is_ok() && used_internal {
                state.fallback_seqs[q_idx] = state.fallback_seqs[q_idx].saturating_add(1);
            }
            r
        };
        if res.is_ok() {
            self.mark_lists_submitted(lists, signals, fallback_sig);
        }
        res
    }

    fn record_init_cmd_buf(
        &self,
        buf: vk::CommandBuffer,
        pending_imgs: &[VkImageEntry],
        pending_bufs: &[super::resource::VkBufferEntry],
    ) -> BackendResult<()> {
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.device
                .raw
                .begin_command_buffer(buf, &begin)
                .map_err(|e| vk_err("begin_command_buffer(init)", e))?;
        }
        if !pending_imgs.is_empty() {
            let img_barriers: Vec<vk::ImageMemoryBarrier2<'_>> = pending_imgs
                .iter()
                .map(|img| {
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                        .src_access_mask(vk::AccessFlags2::NONE)
                        .dst_stage_mask(
                            vk::PipelineStageFlags2::ALL_TRANSFER
                                | vk::PipelineStageFlags2::ALL_COMMANDS,
                        )
                        .dst_access_mask(
                            vk::AccessFlags2::TRANSFER_WRITE
                                | vk::AccessFlags2::MEMORY_READ
                                | vk::AccessFlags2::MEMORY_WRITE,
                        )
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(img.image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: img.aspect,
                            base_mip_level: 0,
                            level_count: img.mip_levels,
                            base_array_layer: 0,
                            layer_count: img.array_layers,
                        })
                })
                .collect();
            let dep = vk::DependencyInfo::default().image_memory_barriers(&img_barriers);
            unsafe {
                self.device.raw.cmd_pipeline_barrier2(buf, &dep);
            }
            let zero_color = vk::ClearColorValue { uint32: [0; 4] };
            let zero_depth = vk::ClearDepthStencilValue {
                depth: 0.0,
                stencil: 0,
            };
            for img in pending_imgs {
                if !img.can_clear || img.desc.sample_desc.count > 1 {
                    continue;
                }
                let range = vk::ImageSubresourceRange {
                    aspect_mask: img.aspect,
                    base_mip_level: 0,
                    level_count: img.mip_levels,
                    base_array_layer: 0,
                    layer_count: img.array_layers,
                };
                unsafe {
                    if img
                        .aspect
                        .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
                    {
                        self.device.raw.cmd_clear_depth_stencil_image(
                            buf,
                            img.image,
                            vk::ImageLayout::GENERAL,
                            &zero_depth,
                            std::slice::from_ref(&range),
                        );
                    } else {
                        self.device.raw.cmd_clear_color_image(
                            buf,
                            img.image,
                            vk::ImageLayout::GENERAL,
                            &zero_color,
                            std::slice::from_ref(&range),
                        );
                    }
                }
            }
        }
        for b in pending_bufs {
            let fill_size = b.vk_size & !3;
            if fill_size > 0 {
                unsafe {
                    self.device
                        .raw
                        .cmd_fill_buffer(buf, b.buffer, 0, fill_size, 0);
                }
            }
        }
        let post_barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
        let post_dep =
            vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&post_barrier));
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(buf, &post_dep);
            self.device
                .raw
                .end_command_buffer(buf)
                .map_err(|e| vk_err("end_command_buffer(init)", e))?;
        }
        Ok(())
    }

    fn end_rendering_slot(&self, slot: &mut CmdListSlot) {
        if slot.rendering_active {
            if let Some((q_pool, q_idx, _, begun)) = slot.active_occlusion
                && begun
            {
                unsafe {
                    self.device.raw.cmd_end_query(slot.buf, q_pool, q_idx);
                }
                slot.active_occlusion = None;
            }
            unsafe {
                self.device.raw.cmd_end_rendering(slot.buf);
            }
            slot.rendering_active = false;
            slot.active_render_extent = vk::Extent2D::default();
            slot.active_render_layers = 0;
            if let Some((q_start, pso_raw, draw_count)) = slot.rp_scope.take() {
                self.prof.end_scope(
                    slot.buf,
                    slot.queue,
                    false,
                    Some(q_start),
                    StampKind::RenderPass,
                    pso_raw,
                    draw_count,
                );
            }
        }
    }

    fn no_attachment_extent(&self, slot: &CmdListSlot) -> vk::Extent2D {
        let mut width = 0u32;
        let mut height = 0u32;
        for vp in &slot.viewports {
            let max_x = vp.x.max(vp.x + vp.width);
            let max_y = vp.y.max(vp.y + vp.height);
            if max_x.is_finite() && max_x > 0.0 {
                width = width.max(max_x.ceil().min(self.max_framebuffer_width as f32) as u32);
            }
            if max_y.is_finite() && max_y > 0.0 {
                height = height.max(max_y.ceil().min(self.max_framebuffer_height as f32) as u32);
            }
        }
        let need_w = width == 0;
        let need_h = height == 0;
        if need_w || need_h {
            for r in &slot.scissors {
                let sc_w = (r.offset.x.max(0) as u32).saturating_add(r.extent.width);
                let sc_h = (r.offset.y.max(0) as u32).saturating_add(r.extent.height);
                if need_w {
                    width = width.max(sc_w);
                }
                if need_h {
                    height = height.max(sc_h);
                }
            }
        }
        if width == 0 {
            width = 4096;
        }
        if height == 0 {
            height = 4096;
        }
        vk::Extent2D {
            width: width.clamp(1, self.max_framebuffer_width),
            height: height.clamp(1, self.max_framebuffer_height),
        }
    }

    fn ensure_rendering_slot(&self, slot: &mut CmdListSlot) {
        if slot.rendering_active {
            return;
        }
        let no_attachments = slot.render_targets.is_empty() && slot.depth_target.is_none();
        let mut extent: Option<vk::Extent2D> = None;
        let mut layers = 1u32;
        if no_attachments {
            extent = Some(self.no_attachment_extent(slot));
            layers = self.max_framebuffer_layers.min(2048).max(1);
        }
        let null_color_att = vk::RenderingAttachmentInfo::default()
            .image_view(vk::ImageView::null())
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::NONE);
        let mut color_stack = [null_color_att; 8];
        let mut color_heap = Vec::new();
        let use_heap = slot.render_targets.len() > color_stack.len();
        if use_heap {
            color_heap.reserve(slot.render_targets.len());
        }
        let mut color_count = 0usize;
        for &(img_id, rtv) in &slot.render_targets {
            let Some(entry) = self.resources.get_image(img_id) else {
                if use_heap {
                    color_heap.push(null_color_att);
                } else {
                    color_stack[color_count] = null_color_att;
                    color_count += 1;
                }
                continue;
            };
            let fmt = if rtv.format != DxgiFormat::UNKNOWN {
                dxgi_to_vk_format(rtv.format, false)
            } else {
                entry.vk_format
            };
            let total_slices = if entry.desc.dimension == 4 {
                (u32::from(entry.desc.depth_or_array_size) >> rtv.mip_slice).max(1)
            } else {
                entry.array_layers
            };
            let (view_type, layer_count) =
                rtv_view_type(rtv.dimension, rtv.array_size, rtv.first_array_slice, total_slices);
            let Ok(view) = self.resources.get_or_create_image_view(
                img_id,
                view_type,
                fmt,
                vk::ImageAspectFlags::COLOR,
                rtv.mip_slice,
                1,
                rtv.first_array_slice,
                layer_count,
                vk::ComponentMapping::default(),
            ) else {
                if use_heap {
                    color_heap.push(null_color_att);
                } else {
                    color_stack[color_count] = null_color_att;
                    color_count += 1;
                }
                continue;
            };
            let att_ext = mip_extent(entry.desc.width as u32, entry.desc.height, rtv.mip_slice);
            extent = Some(match extent {
                Some(cur) => {
                    layers = layers.min(layer_count.max(1));
                    vk::Extent2D {
                        width: cur.width.min(att_ext.width),
                        height: cur.height.min(att_ext.height),
                    }
                }
                None => {
                    layers = layer_count.max(1);
                    att_ext
                }
            });
            let att = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            if use_heap {
                color_heap.push(att);
            } else {
                color_stack[color_count] = att;
                color_count += 1;
            }
        }
        let color_atts: &[vk::RenderingAttachmentInfo<'_>] = if use_heap {
            color_heap.as_slice()
        } else {
            &color_stack[..color_count]
        };
        let mut depth_att = None;
        let mut stencil_att = None;
        if let Some((img_id, dsv)) = slot.depth_target
            && let Some(entry) = self.resources.get_image(img_id)
        {
            let fmt = if dsv.format != DxgiFormat::UNKNOWN {
                dxgi_to_vk_format(dsv.format, true)
            } else {
                entry.vk_format
            };
            let aspect = vk_format_aspect(fmt);
            let (view_type, layer_count) = dsv_view_type(
                dsv.dimension,
                dsv.array_size,
                dsv.first_array_slice,
                entry.array_layers,
            );
            if let Ok(view) = self.resources.get_or_create_image_view(
                img_id,
                view_type,
                fmt,
                aspect,
                dsv.mip_slice,
                1,
                dsv.first_array_slice,
                layer_count,
                vk::ComponentMapping::default(),
            ) {
                let depth_ro = (dsv.flags & 1) != 0;
                let stencil_ro = (dsv.flags & 2) != 0;
                let att_ext = mip_extent(entry.desc.width as u32, entry.desc.height, dsv.mip_slice);
                extent = Some(match extent {
                    Some(cur) => {
                        layers = layers.min(layer_count.max(1));
                        vk::Extent2D {
                            width: cur.width.min(att_ext.width),
                            height: cur.height.min(att_ext.height),
                        }
                    }
                    None => {
                        layers = layer_count.max(1);
                        att_ext
                    }
                });
                if aspect.contains(vk::ImageAspectFlags::DEPTH) {
                    depth_att = Some(
                        vk::RenderingAttachmentInfo::default()
                            .image_view(view)
                            .image_layout(vk::ImageLayout::GENERAL)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(if depth_ro {
                                vk::AttachmentStoreOp::NONE
                            } else {
                                vk::AttachmentStoreOp::STORE
                            }),
                    );
                }
                if aspect.contains(vk::ImageAspectFlags::STENCIL) {
                    stencil_att = Some(
                        vk::RenderingAttachmentInfo::default()
                            .image_view(view)
                            .image_layout(vk::ImageLayout::GENERAL)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(if stencil_ro {
                                vk::AttachmentStoreOp::NONE
                            } else {
                                vk::AttachmentStoreOp::STORE
                            }),
                    );
                }
            }
        }
        let Some(extent) = extent.filter(|e| e.width > 0 && e.height > 0) else {
            return;
        };
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            })
            .layer_count(layers)
            .color_attachments(color_atts);
        if let Some(ref d) = depth_att {
            info = info.depth_attachment(d);
        }
        if let Some(ref s) = stencil_att {
            info = info.stencil_attachment(s);
        }
        crate::prof::inc_begin_rendering();
        if let Some(q_start) = self.prof.begin_scope(slot.buf, slot.queue, false) {
            let pso_raw = slot.bound_gfx_handle.map_or(0, |p| p.index());
            slot.rp_scope = Some((q_start, pso_raw, 0));
        }
        unsafe {
            self.device.raw.cmd_begin_rendering(slot.buf, &info);
            if slot.viewports.is_empty() {
                let default_vp = vk::Viewport {
                    x: 0.0,
                    y: extent.height as f32,
                    width: extent.width as f32,
                    height: -(extent.height as f32),
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                self.device
                    .raw
                    .cmd_set_viewport_with_count(slot.buf, std::slice::from_ref(&default_vp));
                slot.vp_dirty = false;
            } else if slot.vp_dirty {
                self.device
                    .raw
                    .cmd_set_viewport_with_count(slot.buf, &slot.viewports);
                slot.vp_dirty = false;
            }
            if slot.scissors.is_empty() {
                let default_sc = vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                };
                self.device
                    .raw
                    .cmd_set_scissor_with_count(slot.buf, std::slice::from_ref(&default_sc));
                slot.scissor_dirty = false;
            } else if slot.scissor_dirty {
                self.device
                    .raw
                    .cmd_set_scissor_with_count(slot.buf, &slot.scissors);
                slot.scissor_dirty = false;
            }
        }
        slot.rendering_active = true;
        slot.active_render_extent = extent;
        slot.active_render_layers = layers;
        if let Some((q_pool, q_idx, q_flags, begun)) = slot.active_occlusion.as_mut()
            && !*begun
        {
            unsafe {
                self.device
                    .raw
                    .cmd_begin_query(slot.buf, *q_pool, *q_idx, *q_flags);
            }
            *begun = true;
        }
    }

    fn flush_gfx_push(&self, slot: &mut CmdListSlot) {
        if !slot.gfx_push_dirty {
            return;
        }
        let Some(info) = slot.bound_gfx else {
            return;
        };
        unsafe {
            self.device.raw.cmd_push_constants(
                slot.buf,
                info.layout,
                vk::ShaderStageFlags::ALL,
                0,
                as_bytes(&slot.gfx_push),
            );
        }
        slot.gfx_push_dirty = false;
        slot.compute_push_dirty = true;
    }

    fn flush_compute_push(&self, slot: &mut CmdListSlot) {
        if !slot.compute_push_dirty {
            return;
        }
        let Some(info) = slot.bound_compute else {
            return;
        };
        unsafe {
            self.device.raw.cmd_push_constants(
                slot.buf,
                info.layout,
                vk::ShaderStageFlags::ALL,
                0,
                as_bytes(&slot.compute_push),
            );
        }
        slot.compute_push_dirty = false;
        slot.gfx_push_dirty = true;
    }

    pub fn cmd_barrier(
        &self,
        cmd: CmdListHandle,
        globals: &[GlobalBarrier],
        textures: &[TextureBarrier],
        buffers: &[BufferBarrier],
    ) {
        if globals.is_empty() && textures.is_empty() && buffers.is_empty() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let is_copy = slot.queue == QueueKind::Copy;
        let has_mesh = self.device.ext_mesh_shader.is_some();
        let has_accel = self.device.ext_accel_struct.is_some();
        slot.scratch_mem_barriers.clear();
        slot.scratch_img_barriers.clear();
        slot.scratch_buf_barriers.clear();
        for g in globals {
            let (ss, sa) = mask_for_queue(
                map_sync(g.sync[0], has_mesh, has_accel),
                map_access(g.access[0], g.sync[0], has_accel),
                is_copy,
            );
            let (ds, da) = mask_for_queue(
                map_sync(g.sync[1], has_mesh, has_accel),
                map_access(g.access[1], g.sync[1], has_accel),
                is_copy,
            );
            slot.scratch_mem_barriers.push(
                vk::MemoryBarrier2::default()
                    .src_stage_mask(ss)
                    .src_access_mask(sa)
                    .dst_stage_mask(ds)
                    .dst_access_mask(da),
            );
        }
        if !textures.is_empty()
            && !self.forbid_dedicated_copy_image_op(slot.queue, "cmd_barrier(image)")
        {
            for t in textures {
                let Some(entry) = self.resources.get_image(t.image) else {
                    continue;
                };
                let (ss, sa) = mask_for_queue(
                    map_sync(t.sync[0], has_mesh, has_accel),
                    map_access(t.access[0], t.sync[0], has_accel),
                    is_copy,
                );
                let (ds, da) = mask_for_queue(
                    map_sync(t.sync[1], has_mesh, has_accel),
                    map_access(t.access[1], t.sync[1], has_accel),
                    is_copy,
                );
                let mapped_old = map_layout(t.layout[0], entry.swapchain_owned, false);
                let new_layout = map_layout(t.layout[1], entry.swapchain_owned, true);
                let range = subresource_range_from_barrier(
                    t.sub,
                    entry.aspect,
                    entry.mip_levels,
                    entry.array_layers,
                );
                let old_layout = if t.discard
                    || (entry.swapchain_owned && self.resources.take_swapchain_first_use(t.image))
                {
                    vk::ImageLayout::UNDEFINED
                } else {
                    mapped_old
                };
                slot.scratch_img_barriers.push(
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(ss)
                        .src_access_mask(sa)
                        .dst_stage_mask(ds)
                        .dst_access_mask(da)
                        .old_layout(old_layout)
                        .new_layout(new_layout)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(entry.image)
                        .subresource_range(range),
                );
            }
        }
        for b in buffers {
            let Some(entry) = self.resources.get_buffer(b.buffer) else {
                continue;
            };
            let (ss, sa) = mask_for_queue(
                map_sync(b.sync[0], has_mesh, has_accel),
                map_access(b.access[0], b.sync[0], has_accel),
                is_copy,
            );
            let (ds, da) = mask_for_queue(
                map_sync(b.sync[1], has_mesh, has_accel),
                map_access(b.access[1], b.sync[1], has_accel),
                is_copy,
            );
            let size = if b.size == u64::MAX || b.size == 0 {
                vk::WHOLE_SIZE
            } else {
                b.size
            };
            slot.scratch_buf_barriers.push(
                vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(ss)
                    .src_access_mask(sa)
                    .dst_stage_mask(ds)
                    .dst_access_mask(da)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(entry.buffer)
                    .offset(b.offset)
                    .size(size),
            );
        }
        if slot.scratch_mem_barriers.is_empty()
            && slot.scratch_img_barriers.is_empty()
            && slot.scratch_buf_barriers.is_empty()
        {
            return;
        }
        self.end_rendering_slot(&mut slot);
        let has_all_cmd = (crate::prof::stats_enabled() || self.prof.is_per_cmd_profile_active())
            && (slot.scratch_mem_barriers.iter().any(|b| {
                b.src_stage_mask
                    .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                    || b.dst_stage_mask
                        .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
            }) || slot.scratch_buf_barriers.iter().any(|b| {
                b.src_stage_mask
                    .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                    || b.dst_stage_mask
                        .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
            }) || slot.scratch_img_barriers.iter().any(|b| {
                b.src_stage_mask
                    .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                    || b.dst_stage_mask
                        .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
            }));
        crate::prof::inc_barriers_enh(has_all_cmd);
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        let dep = vk::DependencyInfo::default()
            .memory_barriers(&slot.scratch_mem_barriers)
            .buffer_memory_barriers(&slot.scratch_buf_barriers)
            .image_memory_barriers(&slot.scratch_img_barriers);
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(slot.buf, &dep);
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::BarrierEnh,
            0,
            u32::from(has_all_cmd),
        );
    }

    pub fn cmd_legacy_barriers(&self, cmd: CmdListHandle, barriers: &[LegacyBarrier]) {
        if barriers.is_empty() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let is_copy = slot.queue == QueueKind::Copy;
        let has_mesh = self.device.ext_mesh_shader.is_some();
        let has_accel = self.device.ext_accel_struct.is_some();
        slot.scratch_mem_barriers.clear();
        slot.scratch_buf_barriers.clear();
        slot.scratch_img_barriers.clear();
        let mut has_uav = false;
        let uav_src_stage = vk::PipelineStageFlags2::ALL_GRAPHICS
            | vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::TRANSFER
            | if has_accel {
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
            } else {
                vk::PipelineStageFlags2::empty()
            };
        let uav_src_access = vk::AccessFlags2::SHADER_WRITE
            | vk::AccessFlags2::TRANSFER_WRITE
            | if has_accel {
                vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
            } else {
                vk::AccessFlags2::empty()
            };
        let uav_dst_stage = vk::PipelineStageFlags2::ALL_GRAPHICS
            | vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::TRANSFER
            | vk::PipelineStageFlags2::DRAW_INDIRECT
            | if has_accel {
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
            } else {
                vk::PipelineStageFlags2::empty()
            };
        let uav_dst_access = vk::AccessFlags2::SHADER_READ
            | vk::AccessFlags2::SHADER_WRITE
            | vk::AccessFlags2::TRANSFER_READ
            | vk::AccessFlags2::TRANSFER_WRITE
            | vk::AccessFlags2::INDIRECT_COMMAND_READ
            | if has_accel {
                vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                    | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
            } else {
                vk::AccessFlags2::empty()
            };
        let mut skipped_copy_img = false;
        for b in barriers {
            match *b {
                LegacyBarrier::Uav { buffer: None } => {
                    has_uav = true;
                    let (ss, sa) = mask_for_queue(uav_src_stage, uav_src_access, is_copy);
                    let (ds, da) = mask_for_queue(uav_dst_stage, uav_dst_access, is_copy);
                    slot.scratch_mem_barriers.push(
                        vk::MemoryBarrier2::default()
                            .src_stage_mask(ss)
                            .src_access_mask(sa)
                            .dst_stage_mask(ds)
                            .dst_access_mask(da),
                    );
                }
                LegacyBarrier::Uav { buffer: Some(id) } => {
                    if let Some(entry) = self.resources.get_buffer(id) {
                        has_uav = true;
                        let (ss, sa) = mask_for_queue(uav_src_stage, uav_src_access, is_copy);
                        let (ds, da) = mask_for_queue(uav_dst_stage, uav_dst_access, is_copy);
                        slot.scratch_buf_barriers.push(
                            vk::BufferMemoryBarrier2::default()
                                .src_stage_mask(ss)
                                .src_access_mask(sa)
                                .dst_stage_mask(ds)
                                .dst_access_mask(da)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(entry.buffer)
                                .offset(0)
                                .size(vk::WHOLE_SIZE),
                        );
                    }
                }
                LegacyBarrier::BufferTransition {
                    buffer,
                    before,
                    after,
                } => {
                    if let Some(entry) = self.resources.get_buffer(buffer) {
                        let (ss, sa, _) =
                            legacy_state_to_vk(before, false, has_mesh, has_accel);
                        let (ds, da, _) =
                            legacy_state_to_vk(after, false, has_mesh, has_accel);
                        let (ss, sa) = mask_for_queue(ss, sa, is_copy);
                        let (ds, da) = mask_for_queue(ds, da, is_copy);
                        slot.scratch_buf_barriers.push(
                            vk::BufferMemoryBarrier2::default()
                                .src_stage_mask(ss)
                                .src_access_mask(sa)
                                .dst_stage_mask(ds)
                                .dst_access_mask(da)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(entry.buffer)
                                .offset(0)
                                .size(vk::WHOLE_SIZE),
                        );
                    }
                }
                LegacyBarrier::ImageTransition {
                    image,
                    subresource,
                    before,
                    after,
                } => {
                    if skipped_copy_img {
                        continue;
                    }
                    if self.forbid_dedicated_copy_image_op(slot.queue, "cmd_legacy_barriers(image)")
                    {
                        skipped_copy_img = true;
                        continue;
                    }
                    if let Some(entry) = self.resources.get_image(image) {
                        let (ss, sa, raw_old_layout) = legacy_state_to_vk(
                            before,
                            entry.swapchain_owned,
                            has_mesh,
                            has_accel,
                        );
                        let (ds, da, raw_new_layout) = legacy_state_to_vk(
                            after,
                            entry.swapchain_owned,
                            has_mesh,
                            has_accel,
                        );
                        let new_layout = if raw_new_layout == vk::ImageLayout::UNDEFINED {
                            vk::ImageLayout::GENERAL
                        } else {
                            raw_new_layout
                        };
                        let old_layout = if entry.swapchain_owned
                            && self.resources.take_swapchain_first_use(image)
                        {
                            vk::ImageLayout::UNDEFINED
                        } else {
                            raw_old_layout
                        };
                        let (ss, sa) = mask_for_queue(ss, sa, is_copy);
                        let (ds, da) = mask_for_queue(ds, da, is_copy);
                        let range = if subresource == u32::MAX {
                            vk::ImageSubresourceRange {
                                aspect_mask: entry.aspect,
                                base_mip_level: 0,
                                level_count: entry.mip_levels,
                                base_array_layer: 0,
                                layer_count: entry.array_layers,
                            }
                        } else {
                            let (mip, layer, aspect) = decode_subresource(&entry, subresource);
                            vk::ImageSubresourceRange {
                                aspect_mask: aspect,
                                base_mip_level: mip,
                                level_count: 1,
                                base_array_layer: layer,
                                layer_count: 1,
                            }
                        };
                        slot.scratch_img_barriers.push(
                            vk::ImageMemoryBarrier2::default()
                                .src_stage_mask(ss)
                                .src_access_mask(sa)
                                .dst_stage_mask(ds)
                                .dst_access_mask(da)
                                .old_layout(old_layout)
                                .new_layout(new_layout)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .image(entry.image)
                                .subresource_range(range),
                        );
                    }
                }
            }
        }
        if slot.scratch_mem_barriers.is_empty()
            && slot.scratch_buf_barriers.is_empty()
            && slot.scratch_img_barriers.is_empty()
        {
            return;
        }
        self.end_rendering_slot(&mut slot);
        if has_uav {
            crate::prof::inc_barriers_leg_uav();
        } else {
            crate::prof::inc_barriers_leg_other();
        }
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        let dep = vk::DependencyInfo::default()
            .memory_barriers(&slot.scratch_mem_barriers)
            .buffer_memory_barriers(&slot.scratch_buf_barriers)
            .image_memory_barriers(&slot.scratch_img_barriers);
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(slot.buf, &dep);
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            if has_uav {
                StampKind::BarrierLegUav
            } else {
                StampKind::BarrierLegOther
            },
            0,
            barriers.len() as u32,
        );
    }

    pub fn cmd_set_render_targets(
        &self,
        cmd: CmdListHandle,
        color: &[(ImageId, RtvDesc)],
        depth: Option<(ImageId, DsvDesc)>,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if slot.render_targets.as_slice() == color && slot.depth_target == depth {
            return;
        }
        self.end_rendering_slot(&mut slot);
        slot.render_targets.clear();
        slot.render_targets.extend_from_slice(color);
        slot.depth_target = depth;
    }

    pub fn cmd_clear_rtv(
        &self,
        cmd: CmdListHandle,
        image: ImageId,
        desc: &RtvDesc,
        rgba: [f32; 4],
        rects: &[Rect],
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = self.resources.get_image(image) else {
            return;
        };
        let fmt = if desc.format != DxgiFormat::UNKNOWN {
            dxgi_to_vk_format(desc.format, false)
        } else {
            entry.vk_format
        };
        let total_slices = if entry.desc.dimension == 4 {
            (u32::from(entry.desc.depth_or_array_size) >> desc.mip_slice).max(1)
        } else {
            entry.array_layers
        };
        let (view_type, layer_count) = rtv_view_type(
            desc.dimension,
            desc.array_size,
            desc.first_array_slice,
            total_slices,
        );
        let extent = mip_extent(entry.desc.width as u32, entry.desc.height, desc.mip_slice);
        let clear_color = clear_color_for_format(fmt, rgba);
        let clear_layers = layer_count.max(1);
        if slot.rendering_active
            && clear_layers <= slot.active_render_layers
            && let Some(color_idx) = slot.render_targets.iter().position(|&(rt_img, rt_desc)| {
                let rt_fmt = if rt_desc.format != DxgiFormat::UNKNOWN {
                    dxgi_to_vk_format(rt_desc.format, false)
                } else {
                    entry.vk_format
                };
                rt_img == image
                    && rt_fmt == fmt
                    && rt_desc.mip_slice == desc.mip_slice
                    && rt_desc.first_array_slice == desc.first_array_slice
                    && rt_desc.array_size == desc.array_size
                    && rt_desc.dimension == desc.dimension
            })
        {
            let clear_att = vk::ClearAttachment {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                color_attachment: color_idx as u32,
                clear_value: vk::ClearValue { color: clear_color },
            };
            if rects.is_empty() {
                if extent.width <= slot.active_render_extent.width
                    && extent.height <= slot.active_render_extent.height
                {
                    let clear_rect = vk::ClearRect {
                        rect: vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent,
                        },
                        base_array_layer: 0,
                        layer_count: clear_layers,
                    };
                    crate::prof::inc_clears_rtv();
                    unsafe {
                        self.device.raw.cmd_clear_attachments(
                            slot.buf,
                            std::slice::from_ref(&clear_att),
                            std::slice::from_ref(&clear_rect),
                        );
                    }
                    return;
                }
            } else {
                let clear_rects = clamp_clear_rects(rects, extent, clear_layers);
                let fits = clear_rects.iter().all(|r| {
                    r.rect.offset.x.saturating_add(r.rect.extent.width as i32)
                        <= slot.active_render_extent.width as i32
                        && r.rect.offset.y.saturating_add(r.rect.extent.height as i32)
                            <= slot.active_render_extent.height as i32
                });
                if fits {
                    crate::prof::inc_clears_rtv();
                    if !clear_rects.is_empty() {
                        unsafe {
                            self.device.raw.cmd_clear_attachments(
                                slot.buf,
                                std::slice::from_ref(&clear_att),
                                &clear_rects,
                            );
                        }
                    }
                    return;
                }
            }
        }
        self.end_rendering_slot(&mut slot);
        let Ok(view) = self.resources.get_or_create_image_view(
            image,
            view_type,
            fmt,
            vk::ImageAspectFlags::COLOR,
            desc.mip_slice,
            1,
            desc.first_array_slice,
            layer_count,
            vk::ComponentMapping::default(),
        ) else {
            return;
        };
        let load_op = if rects.is_empty() {
            vk::AttachmentLoadOp::CLEAR
        } else {
            vk::AttachmentLoadOp::LOAD
        };
        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(load_op)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue { color: clear_color });
        let info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            })
            .layer_count(layer_count.max(1))
            .color_attachments(std::slice::from_ref(&color_att));
        crate::prof::inc_clears_rtv();
        let q_start = self.prof.begin_scope(slot.buf, slot.queue, false);
        unsafe {
            self.device.raw.cmd_begin_rendering(slot.buf, &info);
            if !rects.is_empty() {
                let clear_att = vk::ClearAttachment {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    color_attachment: 0,
                    clear_value: vk::ClearValue { color: clear_color },
                };
                let clear_rects = clamp_clear_rects(rects, extent, layer_count.max(1));
                if !clear_rects.is_empty() {
                    self.device.raw.cmd_clear_attachments(
                        slot.buf,
                        std::slice::from_ref(&clear_att),
                        &clear_rects,
                    );
                }
            }
            self.device.raw.cmd_end_rendering(slot.buf);
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            false,
            q_start,
            StampKind::ClearRtv,
            0,
            rects.len() as u32,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_clear_dsv(
        &self,
        cmd: CmdListHandle,
        image: ImageId,
        desc: &DsvDesc,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: &[Rect],
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = self.resources.get_image(image) else {
            return;
        };
        let fmt = if desc.format != DxgiFormat::UNKNOWN {
            dxgi_to_vk_format(desc.format, true)
        } else {
            entry.vk_format
        };
        let aspect = vk_format_aspect(fmt);
        let clear_depth = (flags & 1) != 0 && aspect.contains(vk::ImageAspectFlags::DEPTH);
        let clear_stencil = (flags & 2) != 0 && aspect.contains(vk::ImageAspectFlags::STENCIL);
        if !clear_depth && !clear_stencil {
            return;
        }
        let (view_type, layer_count) = dsv_view_type(
            desc.dimension,
            desc.array_size,
            desc.first_array_slice,
            entry.array_layers,
        );
        let extent = mip_extent(entry.desc.width as u32, entry.desc.height, desc.mip_slice);
        let clear_val = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth,
                stencil: u32::from(stencil),
            },
        };
        let clear_layers = layer_count.max(1);
        if slot.rendering_active
            && clear_layers <= slot.active_render_layers
            && let Some((active_img, active_dsv)) = slot.depth_target
        {
            let active_fmt = if active_dsv.format != DxgiFormat::UNKNOWN {
                dxgi_to_vk_format(active_dsv.format, true)
            } else {
                entry.vk_format
            };
            let depth_ro = (active_dsv.flags & 1) != 0;
            let stencil_ro = (active_dsv.flags & 2) != 0;
            let writable = (!clear_depth || !depth_ro) && (!clear_stencil || !stencil_ro);
            if active_img == image
                && active_fmt == fmt
                && active_dsv.mip_slice == desc.mip_slice
                && active_dsv.first_array_slice == desc.first_array_slice
                && active_dsv.array_size == desc.array_size
                && active_dsv.dimension == desc.dimension
                && writable
            {
                let mut clear_aspect = vk::ImageAspectFlags::empty();
                if clear_depth {
                    clear_aspect |= vk::ImageAspectFlags::DEPTH;
                }
                if clear_stencil {
                    clear_aspect |= vk::ImageAspectFlags::STENCIL;
                }
                let clear_att = vk::ClearAttachment {
                    aspect_mask: clear_aspect,
                    color_attachment: 0,
                    clear_value: clear_val,
                };
                if rects.is_empty() {
                    if extent.width <= slot.active_render_extent.width
                        && extent.height <= slot.active_render_extent.height
                    {
                        let clear_rect = vk::ClearRect {
                            rect: vk::Rect2D {
                                offset: vk::Offset2D { x: 0, y: 0 },
                                extent,
                            },
                            base_array_layer: 0,
                            layer_count: clear_layers,
                        };
                        crate::prof::inc_clears_dsv();
                        unsafe {
                            self.device.raw.cmd_clear_attachments(
                                slot.buf,
                                std::slice::from_ref(&clear_att),
                                std::slice::from_ref(&clear_rect),
                            );
                        }
                        return;
                    }
                } else {
                    let clear_rects = clamp_clear_rects(rects, extent, clear_layers);
                    let fits = clear_rects.iter().all(|r| {
                        r.rect.offset.x.saturating_add(r.rect.extent.width as i32)
                            <= slot.active_render_extent.width as i32
                            && r.rect.offset.y.saturating_add(r.rect.extent.height as i32)
                                <= slot.active_render_extent.height as i32
                    });
                    if fits {
                        crate::prof::inc_clears_dsv();
                        if !clear_rects.is_empty() {
                            unsafe {
                                self.device.raw.cmd_clear_attachments(
                                    slot.buf,
                                    std::slice::from_ref(&clear_att),
                                    &clear_rects,
                                );
                            }
                        }
                        return;
                    }
                }
            }
        }
        self.end_rendering_slot(&mut slot);
        let Ok(view) = self.resources.get_or_create_image_view(
            image,
            view_type,
            fmt,
            aspect,
            desc.mip_slice,
            1,
            desc.first_array_slice,
            layer_count,
            vk::ComponentMapping::default(),
        ) else {
            return;
        };
        let depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(if rects.is_empty() && clear_depth {
                vk::AttachmentLoadOp::CLEAR
            } else {
                vk::AttachmentLoadOp::LOAD
            })
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear_val);
        let stencil_att = vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(if rects.is_empty() && clear_stencil {
                vk::AttachmentLoadOp::CLEAR
            } else {
                vk::AttachmentLoadOp::LOAD
            })
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear_val);
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            })
            .layer_count(layer_count.max(1));
        if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            info = info.depth_attachment(&depth_att);
        }
        if aspect.contains(vk::ImageAspectFlags::STENCIL) {
            info = info.stencil_attachment(&stencil_att);
        }
        crate::prof::inc_clears_dsv();
        let q_start = self.prof.begin_scope(slot.buf, slot.queue, false);
        unsafe {
            self.device.raw.cmd_begin_rendering(slot.buf, &info);
            if !rects.is_empty() {
                let mut clear_aspect = vk::ImageAspectFlags::empty();
                if clear_depth {
                    clear_aspect |= vk::ImageAspectFlags::DEPTH;
                }
                if clear_stencil {
                    clear_aspect |= vk::ImageAspectFlags::STENCIL;
                }
                let clear_att = vk::ClearAttachment {
                    aspect_mask: clear_aspect,
                    color_attachment: 0,
                    clear_value: clear_val,
                };
                let clear_rects = clamp_clear_rects(rects, extent, layer_count.max(1));
                if !clear_rects.is_empty() {
                    self.device.raw.cmd_clear_attachments(
                        slot.buf,
                        std::slice::from_ref(&clear_att),
                        &clear_rects,
                    );
                }
            }
            self.device.raw.cmd_end_rendering(slot.buf);
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            false,
            q_start,
            StampKind::ClearDsv,
            0,
            rects.len() as u32,
        );
    }

    pub fn cmd_set_viewports(&self, cmd: CmdListHandle, viewports: &[Viewport]) {
        if viewports.is_empty() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let mut vp_stack = [vk::Viewport::default(); 16];
        let mut vp_heap = Vec::new();
        // Negative viewport height flips Vulkan clip Y to match D3D12 without shader Y negation.
        let vk_vps: &[vk::Viewport] = if viewports.len() <= vp_stack.len() {
            for (i, vp) in viewports.iter().enumerate() {
                vp_stack[i] = vk::Viewport {
                    x: vp.top_left_x,
                    y: vp.top_left_y + vp.height,
                    width: vp.width,
                    height: -vp.height,
                    min_depth: vp.min_depth,
                    max_depth: vp.max_depth,
                };
            }
            &vp_stack[..viewports.len()]
        } else {
            vp_heap.reserve(viewports.len());
            for vp in viewports {
                vp_heap.push(vk::Viewport {
                    x: vp.top_left_x,
                    y: vp.top_left_y + vp.height,
                    width: vp.width,
                    height: -vp.height,
                    min_depth: vp.min_depth,
                    max_depth: vp.max_depth,
                });
            }
            vp_heap.as_slice()
        };
        if !slot.vp_dirty && !slot.dyn_defaults_dirty && viewports_eq(&slot.viewports, vk_vps) {
            return;
        }
        if slot.rendering_active && slot.render_targets.is_empty() && slot.depth_target.is_none() {
            self.end_rendering_slot(&mut slot);
        }
        unsafe {
            self.device
                .raw
                .cmd_set_viewport_with_count(slot.buf, vk_vps);
        }
        slot.viewports.clear();
        slot.viewports.extend_from_slice(vk_vps);
        slot.vp_dirty = false;
    }

    pub fn cmd_set_scissors(&self, cmd: CmdListHandle, rects: &[Rect]) {
        if rects.is_empty() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let mut sc_stack = [vk::Rect2D::default(); 16];
        let mut sc_heap = Vec::new();
        let vk_rects: &[vk::Rect2D] = if rects.len() <= sc_stack.len() {
            for (i, r) in rects.iter().enumerate() {
                let x0 = r.left.max(0);
                let y0 = r.top.max(0);
                let x1 = r.right.max(x0);
                let y1 = r.bottom.max(y0);
                sc_stack[i] = vk::Rect2D {
                    offset: vk::Offset2D { x: x0, y: y0 },
                    extent: vk::Extent2D {
                        width: (x1 - x0) as u32,
                        height: (y1 - y0) as u32,
                    },
                };
            }
            &sc_stack[..rects.len()]
        } else {
            sc_heap.reserve(rects.len());
            for r in rects {
                let x0 = r.left.max(0);
                let y0 = r.top.max(0);
                let x1 = r.right.max(x0);
                let y1 = r.bottom.max(y0);
                sc_heap.push(vk::Rect2D {
                    offset: vk::Offset2D { x: x0, y: y0 },
                    extent: vk::Extent2D {
                        width: (x1 - x0) as u32,
                        height: (y1 - y0) as u32,
                    },
                });
            }
            sc_heap.as_slice()
        };
        if !slot.scissor_dirty
            && !slot.dyn_defaults_dirty
            && slot.scissors.as_slice() == vk_rects
        {
            return;
        }
        if slot.rendering_active && slot.render_targets.is_empty() && slot.depth_target.is_none() {
            self.end_rendering_slot(&mut slot);
        }
        unsafe {
            self.device
                .raw
                .cmd_set_scissor_with_count(slot.buf, vk_rects);
        }
        slot.scissors.clear();
        slot.scissors.extend_from_slice(vk_rects);
        slot.scissor_dirty = false;
    }

    pub fn cmd_set_blend_factor(&self, cmd: CmdListHandle, factor: [f32; 4]) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if !slot.dyn_defaults_dirty && blend_eq(slot.blend_constants, factor) {
            return;
        }
        slot.blend_constants = factor;
        unsafe {
            self.device.raw.cmd_set_blend_constants(slot.buf, &factor);
        }
    }

    pub fn cmd_set_stencil_ref(&self, cmd: CmdListHandle, reference: u32) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if !slot.dyn_defaults_dirty && slot.stencil_ref == reference {
            return;
        }
        slot.stencil_ref = reference;
        unsafe {
            self.device.raw.cmd_set_stencil_reference(
                slot.buf,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                reference,
            );
        }
    }

    pub fn cmd_set_depth_bounds(&self, cmd: CmdListHandle, min: f32, max: f32) {
        if !self.device.caps.depth_bounds {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if !slot.dyn_defaults_dirty
            && slot.depth_bounds.0.to_bits() == min.to_bits()
            && slot.depth_bounds.1.to_bits() == max.to_bits()
        {
            return;
        }
        slot.depth_bounds = (min, max);
        unsafe {
            self.device.raw.cmd_set_depth_bounds(slot.buf, min, max);
        }
    }

    pub fn cmd_set_primitive_topology(&self, cmd: CmdListHandle, topology: u32) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let prev_topo = slot.topology;
        slot.topology = topology;
        let strip_cut = slot
            .bound_gfx
            .map_or(IndexStripCut::Disabled, |g| g.strip_cut);
        let restart = should_enable_primitive_restart(&slot, strip_cut);
        if !slot.dyn_defaults_dirty
            && prev_topo == topology
            && slot.primitive_restart_enabled == Some(restart)
        {
            return;
        }
        let vk_topo = map_topology(topology);
        unsafe {
            self.device
                .raw
                .cmd_set_primitive_topology(slot.buf, vk_topo);
            if slot.primitive_restart_enabled != Some(restart) {
                self.device
                    .raw
                    .cmd_set_primitive_restart_enable(slot.buf, restart);
                slot.primitive_restart_enabled = Some(restart);
            }
        }
    }

    fn bind_pipeline_in_slot(
        &self,
        slot: &mut CmdListSlot,
        pipeline: PipelineId,
        info: PipelineBindingInfo,
    ) {
        let raw = &self.device.raw;
        match info.bind_point {
            vk::PipelineBindPoint::GRAPHICS => {
                let set0 = self.pin_set0(slot);
                let same = slot.bound_gfx_handle == Some(pipeline)
                    && slot.bound_gfx.is_some_and(|b| b.pipeline == info.pipeline)
                    && slot.bound_set0_gfx == set0;
                if !same {
                    unsafe {
                        raw.cmd_bind_pipeline(slot.buf, info.bind_point, info.pipeline);
                    }
                    if slot.bound_set0_gfx != set0 {
                        unsafe {
                            raw.cmd_bind_descriptor_sets(
                                slot.buf,
                                vk::PipelineBindPoint::GRAPHICS,
                                info.layout,
                                0,
                                std::slice::from_ref(&set0),
                                &[],
                            );
                        }
                        slot.bound_set0_gfx = set0;
                    }
                    if let Some(s1) = info.set1 {
                        unsafe {
                            raw.cmd_bind_descriptor_sets(
                                slot.buf,
                                vk::PipelineBindPoint::GRAPHICS,
                                info.layout,
                                1,
                                std::slice::from_ref(&s1),
                                &[],
                            );
                        }
                    }
                    if let Some(s2) = info.set2 {
                        unsafe {
                            raw.cmd_bind_descriptor_sets(
                                slot.buf,
                                vk::PipelineBindPoint::GRAPHICS,
                                info.layout,
                                2,
                                std::slice::from_ref(&s2),
                                &[],
                            );
                        }
                    }
                    slot.bound_gfx = Some(info);
                    slot.bound_gfx_handle = Some(pipeline);
                    slot.gfx_push_dirty = true;
                }
                if slot.dyn_defaults_dirty {
                    unsafe {
                        raw.cmd_set_primitive_topology(slot.buf, map_topology(slot.topology));
                        raw.cmd_set_blend_constants(slot.buf, &slot.blend_constants);
                        raw.cmd_set_stencil_reference(
                            slot.buf,
                            vk::StencilFaceFlags::FRONT_AND_BACK,
                            slot.stencil_ref,
                        );
                        if self.device.caps.depth_bounds {
                            raw.cmd_set_depth_bounds(
                                slot.buf,
                                slot.depth_bounds.0,
                                slot.depth_bounds.1,
                            );
                        }
                    }
                    slot.dyn_defaults_dirty = false;
                }
                if let Some(ds) = info.dyn_state {
                    self.apply_dynamic_graphics_state(slot, ds);
                }
                if !info.is_mesh {
                    let restart = should_enable_primitive_restart(slot, info.strip_cut);
                    if slot.primitive_restart_enabled != Some(restart) {
                        unsafe {
                            raw.cmd_set_primitive_restart_enable(slot.buf, restart);
                        }
                        slot.primitive_restart_enabled = Some(restart);
                    }
                }
            }
            vk::PipelineBindPoint::COMPUTE => {
                let set0 = self.pin_set0(slot);
                let same = slot.bound_compute_handle == Some(pipeline)
                    && slot
                        .bound_compute
                        .is_some_and(|b| b.pipeline == info.pipeline)
                    && slot.bound_set0_compute == set0;
                if !same {
                    unsafe {
                        raw.cmd_bind_pipeline(slot.buf, info.bind_point, info.pipeline);
                    }
                    if slot.bound_set0_compute != set0 {
                        unsafe {
                            raw.cmd_bind_descriptor_sets(
                                slot.buf,
                                vk::PipelineBindPoint::COMPUTE,
                                info.layout,
                                0,
                                std::slice::from_ref(&set0),
                                &[],
                            );
                        }
                        slot.bound_set0_compute = set0;
                    }
                    if let Some(s1) = info.set1 {
                        unsafe {
                            raw.cmd_bind_descriptor_sets(
                                slot.buf,
                                vk::PipelineBindPoint::COMPUTE,
                                info.layout,
                                1,
                                std::slice::from_ref(&s1),
                                &[],
                            );
                        }
                    }
                    slot.bound_compute = Some(info);
                    slot.bound_compute_handle = Some(pipeline);
                    slot.compute_push_dirty = true;
                }
            }
            _ => {}
        }
    }

    pub fn cmd_set_pipeline(&self, cmd: CmdListHandle, pipeline: PipelineId) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let Some(info) = self.pipelines.get_pipeline(pipeline) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.bind_pipeline_in_slot(&mut slot, pipeline, info);
    }

    pub fn cmd_set_descriptor_heaps(
        &self,
        cmd: CmdListHandle,
        _view_heap: Option<DescHeapHandle>,
        _sampler_heap: Option<DescHeapHandle>,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let set0 = self.pin_set0(&mut slot);
        if let Some(info) = slot.bound_gfx {
            if slot.bound_set0_gfx != set0 {
                unsafe {
                    self.device.raw.cmd_bind_descriptor_sets(
                        slot.buf,
                        vk::PipelineBindPoint::GRAPHICS,
                        info.layout,
                        0,
                        std::slice::from_ref(&set0),
                        &[],
                    );
                }
                slot.bound_set0_gfx = set0;
            }
        } else {
            slot.bound_set0_gfx = vk::DescriptorSet::null();
        }
        if let Some(info) = slot.bound_compute {
            if slot.bound_set0_compute != set0 {
                unsafe {
                    self.device.raw.cmd_bind_descriptor_sets(
                        slot.buf,
                        vk::PipelineBindPoint::COMPUTE,
                        info.layout,
                        0,
                        std::slice::from_ref(&set0),
                        &[],
                    );
                }
                slot.bound_set0_compute = set0;
            }
        } else {
            slot.bound_set0_compute = vk::DescriptorSet::null();
        }
    }

    pub fn cmd_set_root_constants(
        &self,
        cmd: CmdListHandle,
        compute: bool,
        param_idx: u32,
        values: &[u32],
        dest_offset: u32,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if compute {
            let start = dest_offset as usize;
            let len = values
                .len()
                .min(slot.compute_push.cs_user_data.len().saturating_sub(start));
            if len > 0 {
                let dst = &mut slot.compute_push.cs_user_data[start..start + len];
                let src = &values[..len];
                if dst != src {
                    dst.copy_from_slice(src);
                    slot.compute_push_dirty = true;
                }
            }
        } else {
            let dst = if param_idx == 0 {
                &mut slot.gfx_push.stage0_user_data
            } else {
                &mut slot.gfx_push.ps_user_data
            };
            let start = dest_offset as usize;
            let len = values.len().min(dst.len().saturating_sub(start));
            if len > 0 {
                let slice = &mut dst[start..start + len];
                let src = &values[..len];
                if slice != src {
                    slice.copy_from_slice(src);
                    slot.gfx_push_dirty = true;
                }
            }
        }
    }

    pub fn cmd_set_root_cbv(&self, cmd: CmdListHandle, compute: bool, param_idx: u32, gpu_va: u64) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if compute {
            let target = if param_idx == 0 {
                &mut slot.compute_push.globals_bda
            } else {
                &mut slot.compute_push.cs_root_bda
            };
            if *target != gpu_va {
                *target = gpu_va;
                slot.compute_push_dirty = true;
            }
        } else {
            let target = match param_idx {
                0 => &mut slot.gfx_push.globals_bda,
                1 => &mut slot.gfx_push.stage0_root_bda,
                _ => &mut slot.gfx_push.ps_root_bda,
            };
            if *target != gpu_va {
                *target = gpu_va;
                slot.gfx_push_dirty = true;
            }
        }
    }

    pub fn cmd_set_root_srv(&self, cmd: CmdListHandle, compute: bool, param_idx: u32, gpu_va: u64) {
        self.cmd_set_root_cbv(cmd, compute, param_idx, gpu_va);
    }

    pub fn cmd_set_root_uav(&self, cmd: CmdListHandle, compute: bool, param_idx: u32, gpu_va: u64) {
        self.cmd_set_root_cbv(cmd, compute, param_idx, gpu_va);
    }

    pub fn cmd_set_root_table(
        &self,
        cmd: CmdListHandle,
        compute: bool,
        param_idx: u32,
        _heap: DescHeapHandle,
        slot_idx: u32,
    ) {
        self.cmd_set_root_constants(cmd, compute, param_idx, &[slot_idx], 0);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_bind_draw_state(
        &self,
        cmd: CmdListHandle,
        compute: bool,
        pipeline: Option<PipelineId>,
        globals_bda: u64,
        root1_bda: u64,
        root2_bda: Option<u64>,
        ud0: Option<&[u32]>,
        ud1: Option<&[u32]>,
    ) {
        let pipeline_info =
            pipeline.and_then(|p| self.pipelines.get_pipeline(p).map(|info| (p, info)));
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((p, info)) = pipeline_info {
            self.bind_pipeline_in_slot(&mut slot, p, info);
        }
        if compute {
            if slot.compute_push.globals_bda != globals_bda {
                slot.compute_push.globals_bda = globals_bda;
                slot.compute_push_dirty = true;
            }
            if slot.compute_push.cs_root_bda != root1_bda {
                slot.compute_push.cs_root_bda = root1_bda;
                slot.compute_push_dirty = true;
            }
            if let Some(r2) = root2_bda
                && slot.compute_push.cs_root_bda != r2
            {
                slot.compute_push.cs_root_bda = r2;
                slot.compute_push_dirty = true;
            }
            if let Some(u0) = ud0 {
                let len = u0.len().min(slot.compute_push.cs_user_data.len());
                if len > 0 {
                    let dst = &mut slot.compute_push.cs_user_data[..len];
                    let src = &u0[..len];
                    if dst != src {
                        dst.copy_from_slice(src);
                        slot.compute_push_dirty = true;
                    }
                }
            }
            if let Some(u1) = ud1 {
                let len = u1.len().min(slot.compute_push.cs_user_data.len());
                if len > 0 {
                    let dst = &mut slot.compute_push.cs_user_data[..len];
                    let src = &u1[..len];
                    if dst != src {
                        dst.copy_from_slice(src);
                        slot.compute_push_dirty = true;
                    }
                }
            }
        } else {
            if slot.gfx_push.globals_bda != globals_bda {
                slot.gfx_push.globals_bda = globals_bda;
                slot.gfx_push_dirty = true;
            }
            if slot.gfx_push.stage0_root_bda != root1_bda {
                slot.gfx_push.stage0_root_bda = root1_bda;
                slot.gfx_push_dirty = true;
            }
            if let Some(r2) = root2_bda
                && slot.gfx_push.ps_root_bda != r2
            {
                slot.gfx_push.ps_root_bda = r2;
                slot.gfx_push_dirty = true;
            }
            if let Some(u0) = ud0 {
                let len = u0.len().min(slot.gfx_push.stage0_user_data.len());
                if len > 0 {
                    let dst = &mut slot.gfx_push.stage0_user_data[..len];
                    let src = &u0[..len];
                    if dst != src {
                        dst.copy_from_slice(src);
                        slot.gfx_push_dirty = true;
                    }
                }
            }
            if let Some(u1) = ud1 {
                let len = u1.len().min(slot.gfx_push.ps_user_data.len());
                if len > 0 {
                    let dst = &mut slot.gfx_push.ps_user_data[..len];
                    let src = &u1[..len];
                    if dst != src {
                        dst.copy_from_slice(src);
                        slot.gfx_push_dirty = true;
                    }
                }
            }
        }
    }

    fn ensure_index_buffer_bound(&self, slot: &mut CmdListSlot) {
        if slot.index_buffer_bound {
            return;
        }
        let (dummy_buf, _) = self.resources.dummy_zero_buffer();
        if dummy_buf != vk::Buffer::null() {
            unsafe {
                self.device
                    .raw
                    .cmd_bind_index_buffer(slot.buf, dummy_buf, 0, vk::IndexType::UINT32);
            }
            slot.index_buffer_bound = true;
        }
    }

    pub fn cmd_set_vertex_buffers(
        &self,
        cmd: CmdListHandle,
        start_slot: u32,
        views: &[VertexBufferView],
    ) {
        if views.is_empty() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let end = start_slot as usize + views.len();
        if slot.vertex_buffers.len() < end {
            slot.vertex_buffers.resize(end, VertexBufferView::default());
        }
        let (dummy_buf, dummy_size) = self.resources.dummy_zero_buffer();
        const INLINE_VBS: usize = 16;
        if views.len() <= INLINE_VBS {
            let mut vk_bufs = [vk::Buffer::null(); INLINE_VBS];
            let mut offsets = [0 as vk::DeviceSize; INLINE_VBS];
            let mut sizes = [0 as vk::DeviceSize; INLINE_VBS];
            let mut strides = [0 as vk::DeviceSize; INLINE_VBS];
            for (i, &v) in views.iter().enumerate() {
                slot.vertex_buffers[start_slot as usize + i] = v;
                let (buf, off, size) = if v.buffer_location != 0 {
                    if let Some((b, o, rem)) = self.resources.resolve_buffer_va(v.buffer_location) {
                        (b, o, u64::from(v.size_in_bytes).min(rem).max(1))
                    } else {
                        (dummy_buf, 0, dummy_size)
                    }
                } else {
                    (dummy_buf, 0, dummy_size)
                };
                vk_bufs[i] = buf;
                offsets[i] = off;
                sizes[i] = size;
                strides[i] = u64::from(v.stride_in_bytes);
            }
            let n = views.len();
            unsafe {
                self.device.raw.cmd_bind_vertex_buffers2(
                    slot.buf,
                    start_slot,
                    &vk_bufs[..n],
                    &offsets[..n],
                    Some(&sizes[..n]),
                    Some(&strides[..n]),
                );
            }
        } else {
            let mut vk_bufs = Vec::with_capacity(views.len());
            let mut offsets = Vec::with_capacity(views.len());
            let mut sizes = Vec::with_capacity(views.len());
            let mut strides = Vec::with_capacity(views.len());
            for (i, &v) in views.iter().enumerate() {
                slot.vertex_buffers[start_slot as usize + i] = v;
                let (buf, off, size) = if v.buffer_location != 0 {
                    if let Some((b, o, rem)) = self.resources.resolve_buffer_va(v.buffer_location) {
                        (b, o, u64::from(v.size_in_bytes).min(rem).max(1))
                    } else {
                        (dummy_buf, 0, dummy_size)
                    }
                } else {
                    (dummy_buf, 0, dummy_size)
                };
                vk_bufs.push(buf);
                offsets.push(off);
                sizes.push(size);
                strides.push(u64::from(v.stride_in_bytes));
            }
            unsafe {
                self.device.raw.cmd_bind_vertex_buffers2(
                    slot.buf,
                    start_slot,
                    &vk_bufs,
                    &offsets,
                    Some(&sizes),
                    Some(&strides),
                );
            }
        }
    }

    pub fn cmd_set_index_buffer(&self, cmd: CmdListHandle, view: Option<IndexBufferView>) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        slot.index_buffer = view;
        if let Some(ib) = view {
            let idx_type = if ib.format == DxgiFormat::R16_UINT {
                vk::IndexType::UINT16
            } else {
                vk::IndexType::UINT32
            };
            let (dummy_buf, _) = self.resources.dummy_zero_buffer();
            let (buf, off) = if ib.buffer_location != 0 {
                self.resources
                    .resolve_buffer_va(ib.buffer_location)
                    .map_or((dummy_buf, 0), |(b, o, _)| (b, o))
            } else {
                (dummy_buf, 0)
            };
            if buf != vk::Buffer::null() {
                unsafe {
                    self.device
                        .raw
                        .cmd_bind_index_buffer(slot.buf, buf, off, idx_type);
                }
                slot.index_buffer_bound = true;
            }
        } else {
            slot.index_buffer_bound = false;
        }
        if let Some(g) = slot.bound_gfx
            && !g.is_mesh
        {
            let restart = should_enable_primitive_restart(&slot, g.strip_cut);
            if slot.primitive_restart_enabled != Some(restart) {
                unsafe {
                    self.device
                        .raw
                        .cmd_set_primitive_restart_enable(slot.buf, restart);
                }
                slot.primitive_restart_enabled = Some(restart);
            }
        }
    }

    pub fn cmd_draw_instanced(
        &self,
        cmd: CmdListHandle,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.ensure_rendering_slot(&mut slot);
        self.flush_gfx_push(&mut slot);
        crate::prof::inc_draws();
        slot.note_rp_draw();
        unsafe {
            self.device.raw.cmd_draw(
                slot.buf,
                vertex_count,
                instance_count,
                start_vertex,
                start_instance,
            );
        }
    }

    pub fn cmd_draw_indexed_instanced(
        &self,
        cmd: CmdListHandle,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.ensure_rendering_slot(&mut slot);
        self.ensure_index_buffer_bound(&mut slot);
        self.flush_gfx_push(&mut slot);
        crate::prof::inc_draws();
        slot.note_rp_draw();
        unsafe {
            self.device.raw.cmd_draw_indexed(
                slot.buf,
                index_count,
                instance_count,
                start_index,
                base_vertex,
                start_instance,
            );
        }
    }

    pub fn cmd_dispatch(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        self.flush_compute_push(&mut slot);
        crate::prof::inc_dispatches();
        let pso_raw = slot.bound_compute_handle.map_or(0, |p| p.index());
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        unsafe {
            self.device.raw.cmd_dispatch(slot.buf, x, y, z);
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::Compute,
            pso_raw,
            0,
        );
    }

    pub fn cmd_dispatch_mesh(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) {
        let Some(ext) = self.device.ext_mesh_shader.as_ref() else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.ensure_rendering_slot(&mut slot);
        self.flush_gfx_push(&mut slot);
        crate::prof::inc_mesh_draws();
        slot.note_rp_draw();
        unsafe {
            ext.cmd_draw_mesh_tasks(slot.buf, x, y, z);
        }
    }

    fn emit_indirect_read_barrier_outside_pass(&self, slot: &mut CmdListSlot) {
        if !slot.rendering_active {
            self.emit_indirect_read_barrier(slot);
        }
    }

    fn emit_indirect_read_barrier(&self, slot: &mut CmdListSlot) {
        self.end_rendering_slot(slot);
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(
                vk::PipelineStageFlags2::ALL_GRAPHICS
                    | vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::TRANSFER,
            )
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
            .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ);
        let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(slot.buf, &dep);
        }
    }

    fn clamp_indirect_args(
        &self,
        slot: &mut CmdListSlot,
        kind: u32,
        stride: u64,
        max_count: u32,
        arg_entry: &super::resource::VkBufferEntry,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) -> Option<(vk::Buffer, u64)> {
        self.end_rendering_slot(slot);
        if arg_entry.gpu_va == 0 {
            return None;
        }
        let cva = match count_buf {
            Some((cbuf_id, coff)) => match self.resources.get_buffer(cbuf_id) {
                Some(entry) if entry.gpu_va != 0 => entry.gpu_va + coff,
                _ => return None,
            },
            None => 0,
        };
        let args_bytes = (u64::from(max_count) * stride).next_multiple_of(4);
        let need_bytes = args_bytes.max(4).next_multiple_of(64);
        let Some((scratch, scratch_off)) = self.ensure_dispatch_scratch(slot, need_bytes) else {
            tracing::warn!(
                kind,
                max_count,
                need_bytes,
                "skipping indirect clamp: scratch allocation failed"
            );
            return None;
        };
        let Some(budget) = self.ensure_dispatch_budget(slot) else {
            tracing::warn!(
                kind,
                max_count,
                "skipping indirect clamp: budget allocation failed"
            );
            return None;
        };
        if scratch.gpu_va == 0 || budget.gpu_va == 0 {
            self.warn_limited(format_args!(
                "skipping indirect clamp: zero internal GPU VA (scratch={:#x}, budget={:#x})",
                scratch.gpu_va, budget.gpu_va
            ));
            return None;
        }
        let params = IndirectClampParams {
            kind,
            stride: stride as u32,
            records: max_count,
            args_offset: 0,
            has_count: u32::from(count_buf.is_some()),
            count_offset: 0,
        };
        let mut pre_barriers = [vk::BufferMemoryBarrier2::default(); 2];
        let mut pre_count = 0usize;
        let comp_to_ind = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
            .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(scratch.buffer)
            .offset(scratch_off)
            .size(need_bytes);
        let raw = &self.device.raw;
        crate::prof::inc_clamps_inline();
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        if !slot.dispatch_budget_zeroed {
            unsafe {
                raw.cmd_fill_buffer(slot.buf, budget.buffer, 0, 64, 0);
            }
            slot.dispatch_budget_zeroed = true;
            pre_barriers[pre_count] = vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(budget.buffer)
                .offset(0)
                .size(64);
            pre_count += 1;
        }
        if count_buf.is_some() {
            unsafe {
                raw.cmd_fill_buffer(slot.buf, scratch.buffer, scratch_off, need_bytes, 0);
            }
            pre_barriers[pre_count] = vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(scratch.buffer)
                .offset(scratch_off)
                .size(need_bytes);
            pre_count += 1;
        }
        if pre_count > 0 {
            unsafe {
                let dep1 = vk::DependencyInfo::default()
                    .buffer_memory_barriers(&pre_barriers[..pre_count]);
                raw.cmd_pipeline_barrier2(slot.buf, &dep1);
            }
        }
        self.shaders.dispatch_indirect_clamp(
            slot.buf,
            &params,
            arg_entry.gpu_va + arg_offset,
            cva,
            scratch.gpu_va + scratch_off,
            budget.gpu_va,
        );
        slot.gfx_push_dirty = true;
        slot.compute_push_dirty = true;
        unsafe {
            let dep2 = vk::DependencyInfo::default()
                .buffer_memory_barriers(std::slice::from_ref(&comp_to_ind));
            raw.cmd_pipeline_barrier2(slot.buf, &dep2);
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::ClampInline,
            0,
            max_count,
        );
        if let Some(info) = slot.bound_compute {
            let set0 = self.pin_set0(slot);
            unsafe {
                raw.cmd_bind_pipeline(slot.buf, vk::PipelineBindPoint::COMPUTE, info.pipeline);
                raw.cmd_bind_descriptor_sets(
                    slot.buf,
                    vk::PipelineBindPoint::COMPUTE,
                    info.layout,
                    0,
                    std::slice::from_ref(&set0),
                    &[],
                );
                if let Some(s1) = info.set1 {
                    raw.cmd_bind_descriptor_sets(
                        slot.buf,
                        vk::PipelineBindPoint::COMPUTE,
                        info.layout,
                        1,
                        std::slice::from_ref(&s1),
                        &[],
                    );
                }
            }
            slot.bound_set0_compute = set0;
        } else {
            slot.bound_set0_compute = vk::DescriptorSet::null();
        }
        Some((scratch.buffer, scratch_off))
    }

    pub fn cmd_execute_indirect(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) {
        if max_count == 0 {
            return;
        }
        let Some(sig_info) = self.pipelines.get_command_signature(sig) else {
            return;
        };
        let Some(arg_entry) = self.resources.get_buffer(arg_buf) else {
            return;
        };
        let count_vk = count_buf.and_then(|(b, off)| {
            self.resources
                .get_buffer(b)
                .map(|entry| (entry.buffer, off))
        });
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let raw = &self.device.raw;
        match sig_info.kind {
            IndirectKind::Draw => {
                let stride = u64::from(sig_info.byte_stride.max(16));
                let (ind_buf, ind_off, ind_stride) =
                    if (clamp_indirect_mask() & CLAMP_BIT_DRAW) != 0 {
                        match self.clamp_indirect_args(
                            &mut slot,
                            0,
                            stride,
                            max_count,
                            &arg_entry,
                            arg_offset,
                            count_buf,
                        ) {
                            Some((buf, off)) => (buf, off, stride as u32),
                            None => {
                                self.emit_indirect_read_barrier_outside_pass(&mut slot);
                                (arg_entry.buffer, arg_offset, stride as u32)
                            }
                        }
                    } else {
                        self.emit_indirect_read_barrier_outside_pass(&mut slot);
                        (arg_entry.buffer, arg_offset, stride as u32)
                    };
                self.ensure_rendering_slot(&mut slot);
                self.flush_gfx_push(&mut slot);
                crate::prof::inc_draws_ind();
                slot.note_rp_draw();
                unsafe {
                    if let Some((cbuf, coff)) = count_vk {
                        raw.cmd_draw_indirect_count(
                            slot.buf,
                            ind_buf,
                            ind_off,
                            cbuf,
                            coff,
                            max_count,
                            ind_stride,
                        );
                    } else {
                        raw.cmd_draw_indirect(slot.buf, ind_buf, ind_off, max_count, ind_stride);
                    }
                }
            }
            IndirectKind::DrawIndexed => {
                let stride = u64::from(sig_info.byte_stride.max(20));
                let (ind_buf, ind_off, ind_stride) =
                    if (clamp_indirect_mask() & CLAMP_BIT_INDEXED) != 0 {
                        match self.clamp_indirect_args(
                            &mut slot,
                            1,
                            stride,
                            max_count,
                            &arg_entry,
                            arg_offset,
                            count_buf,
                        ) {
                            Some((buf, off)) => (buf, off, stride as u32),
                            None => {
                                self.emit_indirect_read_barrier_outside_pass(&mut slot);
                                (arg_entry.buffer, arg_offset, stride as u32)
                            }
                        }
                    } else {
                        self.emit_indirect_read_barrier_outside_pass(&mut slot);
                        (arg_entry.buffer, arg_offset, stride as u32)
                    };
                self.ensure_rendering_slot(&mut slot);
                self.ensure_index_buffer_bound(&mut slot);
                self.flush_gfx_push(&mut slot);
                crate::prof::inc_draws_ind();
                slot.note_rp_draw();
                unsafe {
                    if let Some((cbuf, coff)) = count_vk {
                        raw.cmd_draw_indexed_indirect_count(
                            slot.buf,
                            ind_buf,
                            ind_off,
                            cbuf,
                            coff,
                            max_count,
                            ind_stride,
                        );
                    } else {
                        raw.cmd_draw_indexed_indirect(
                            slot.buf,
                            ind_buf,
                            ind_off,
                            max_count,
                            ind_stride,
                        );
                    }
                }
            }
            IndirectKind::Dispatch => {
                let stride = u64::from(sig_info.byte_stride.max(12));
                let (ind_buf, ind_off) = if (clamp_indirect_mask() & CLAMP_BIT_DISPATCH) != 0
                    || count_buf.is_some()
                {
                    match self.clamp_indirect_args(
                        &mut slot,
                        2,
                        stride,
                        max_count,
                        &arg_entry,
                        arg_offset,
                        count_buf,
                    ) {
                        Some(pair) => pair,
                        None if count_buf.is_some() => return,
                        None => {
                            self.emit_indirect_read_barrier(&mut slot);
                            (arg_entry.buffer, arg_offset)
                        }
                    }
                } else {
                    self.emit_indirect_read_barrier(&mut slot);
                    (arg_entry.buffer, arg_offset)
                };
                self.flush_compute_push(&mut slot);
                crate::prof::inc_dispatches_ind();
                let pso_raw = slot.bound_compute_handle.map_or(0, |p| p.index());
                let q_start = self
                    .prof
                    .begin_scope(slot.buf, slot.queue, slot.rendering_active);
                unsafe {
                    for i in 0..u64::from(max_count) {
                        raw.cmd_dispatch_indirect(slot.buf, ind_buf, ind_off + i * stride);
                    }
                }
                self.prof.end_scope(
                    slot.buf,
                    slot.queue,
                    slot.rendering_active,
                    q_start,
                    StampKind::ComputeInd,
                    pso_raw,
                    max_count,
                );
            }
            IndirectKind::DispatchMesh => {
                let Some(ext) = self.device.ext_mesh_shader.as_ref() else {
                    return;
                };
                let stride = u64::from(sig_info.byte_stride.max(12));
                let (ind_buf, ind_off, ind_stride) =
                    if (clamp_indirect_mask() & CLAMP_BIT_MESH) != 0 {
                        match self.clamp_indirect_args(
                            &mut slot,
                            10,
                            stride,
                            max_count,
                            &arg_entry,
                            arg_offset,
                            count_buf,
                        ) {
                            Some((buf, off)) => (buf, off, stride as u32),
                            None => {
                                self.emit_indirect_read_barrier_outside_pass(&mut slot);
                                (arg_entry.buffer, arg_offset, stride as u32)
                            }
                        }
                    } else {
                        self.emit_indirect_read_barrier_outside_pass(&mut slot);
                        (arg_entry.buffer, arg_offset, stride as u32)
                    };
                self.ensure_rendering_slot(&mut slot);
                self.flush_gfx_push(&mut slot);
                crate::prof::inc_mesh_ind();
                slot.note_rp_draw();
                unsafe {
                    if let Some((cbuf, coff)) = count_vk {
                        ext.cmd_draw_mesh_tasks_indirect_count(
                            slot.buf,
                            ind_buf,
                            ind_off,
                            cbuf,
                            coff,
                            max_count,
                            ind_stride,
                        );
                    } else {
                        ext.cmd_draw_mesh_tasks_indirect(
                            slot.buf,
                            ind_buf,
                            ind_off,
                            max_count,
                            ind_stride,
                        );
                    }
                }
            }
        }
    }

    pub fn cmd_execute_indirect_direct(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) {
        if max_count == 0 {
            return;
        }
        if clamp_indirect_mask() == 0xF || count_buf.is_some() {
            self.cmd_execute_indirect(cmd, sig, max_count, arg_buf, arg_offset, count_buf);
            return;
        }
        let Some(sig_info) = self.pipelines.get_command_signature(sig) else {
            return;
        };
        if !matches!(sig_info.kind, IndirectKind::Dispatch) {
            self.cmd_execute_indirect(cmd, sig, max_count, arg_buf, arg_offset, count_buf);
            return;
        }
        let Some(arg_entry) = self.resources.get_buffer(arg_buf) else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        let raw = &self.device.raw;
        let stride = u64::from(sig_info.byte_stride.max(12));
        self.flush_compute_push(&mut slot);
        crate::prof::inc_dispatches_ind_direct();
        let pso_raw = slot.bound_compute_handle.map_or(0, |p| p.index());
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        unsafe {
            for i in 0..u64::from(max_count) {
                raw.cmd_dispatch_indirect(slot.buf, arg_entry.buffer, arg_offset + i * stride);
            }
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::ComputeIndDirect,
            pso_raw,
            max_count,
        );
    }

    pub fn cmd_copy_buffer_region(
        &self,
        cmd: CmdListHandle,
        dst: BufferId,
        dst_offset: u64,
        src: BufferId,
        src_offset: u64,
        bytes: u64,
    ) {
        if bytes == 0 {
            return;
        }
        let region = CopyBufferRegion {
            dst_offset,
            src_offset,
            size: bytes,
        };
        self.cmd_copy_buffer_regions(cmd, dst, src, std::slice::from_ref(&region));
    }

    pub fn cmd_copy_buffer_regions(
        &self,
        cmd: CmdListHandle,
        dst: BufferId,
        src: BufferId,
        regions: &[CopyBufferRegion],
    ) {
        if regions.is_empty() {
            return;
        }
        const INLINE_REGIONS: usize = 32;
        let mut stack_regions = [vk::BufferCopy::default(); INLINE_REGIONS];
        let mut heap_regions = Vec::new();
        let mut stack_len = 0usize;
        let mut total_bytes = 0u64;
        if regions.len() <= INLINE_REGIONS {
            for r in regions {
                if r.size == 0 {
                    continue;
                }
                stack_regions[stack_len] = vk::BufferCopy {
                    src_offset: r.src_offset,
                    dst_offset: r.dst_offset,
                    size: r.size,
                };
                stack_len += 1;
                total_bytes = total_bytes.saturating_add(r.size);
            }
            if stack_len == 0 {
                return;
            }
        } else {
            heap_regions.reserve(regions.len());
            for r in regions {
                if r.size == 0 {
                    continue;
                }
                heap_regions.push(vk::BufferCopy {
                    src_offset: r.src_offset,
                    dst_offset: r.dst_offset,
                    size: r.size,
                });
                total_bytes = total_bytes.saturating_add(r.size);
            }
            if heap_regions.is_empty() {
                return;
            }
        }
        let vk_regions: &[vk::BufferCopy] = if regions.len() <= INLINE_REGIONS {
            &stack_regions[..stack_len]
        } else {
            heap_regions.as_slice()
        };
        let (Some(d), Some(s)) = (
            self.resources.get_buffer(dst),
            self.resources.get_buffer(src),
        ) else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        crate::prof::inc_buf_copies();
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        unsafe {
            self.device
                .raw
                .cmd_copy_buffer(slot.buf, s.buffer, d.buffer, vk_regions);
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::CopyBuf,
            0,
            total_bytes.min(u64::from(u32::MAX)) as u32,
        );
    }

    fn copy_image_via_staging(
        &self,
        slot: &mut CmdListSlot,
        src_img: vk::Image,
        dst: &VkImageEntry,
        src_regions: &[vk::BufferImageCopy],
        dst_regions: &[vk::BufferImageCopy],
        staging_bytes: u64,
    ) {
        let Ok(staging_id) = self.resources.create_buffer_no_zero(
            MemoryKind::Card,
            MemoryPool::Copies,
            staging_bytes.max(16),
            false,
            false,
        ) else {
            return;
        };
        let Some(staging) = self.resources.get_buffer(staging_id) else {
            self.resources.destroy_buffer(staging_id);
            return;
        };
        slot.retired_buffers.push(staging_id);
        let mid_barrier = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(staging.buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        let mid_dep = vk::DependencyInfo::default()
            .buffer_memory_barriers(std::slice::from_ref(&mid_barrier));
        let (post_dst_stage, post_dst_access) = mask_for_queue(
            vk::PipelineStageFlags2::ALL_GRAPHICS
                | vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::SHADER_WRITE
                | vk::AccessFlags2::COLOR_ATTACHMENT_READ
                | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags2::TRANSFER_READ
                | vk::AccessFlags2::TRANSFER_WRITE,
            slot.queue == QueueKind::Copy,
        );
        let post_barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(post_dst_stage)
            .dst_access_mask(post_dst_access)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(dst.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: dst.aspect,
                base_mip_level: 0,
                level_count: dst.mip_levels,
                base_array_layer: 0,
                layer_count: dst.array_layers,
            });
        let post_dep = vk::DependencyInfo::default()
            .image_memory_barriers(std::slice::from_ref(&post_barrier));
        unsafe {
            self.device.raw.cmd_copy_image_to_buffer(
                slot.buf,
                src_img,
                vk::ImageLayout::GENERAL,
                staging.buffer,
                src_regions,
            );
            self.device.raw.cmd_pipeline_barrier2(slot.buf, &mid_dep);
            self.device.raw.cmd_copy_buffer_to_image(
                slot.buf,
                staging.buffer,
                dst.image,
                vk::ImageLayout::GENERAL,
                dst_regions,
            );
            self.device.raw.cmd_pipeline_barrier2(slot.buf, &post_dep);
        }
    }

    pub fn cmd_copy_image_whole(&self, cmd: CmdListHandle, dst: ImageId, src: ImageId) {
        let (Some(d), Some(s)) = (self.resources.get_image(dst), self.resources.get_image(src))
        else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if self.forbid_dedicated_copy_image_op(slot.queue, "cmd_copy_image_whole") {
            return;
        }
        self.end_rendering_slot(&mut slot);
        let mips = d.mip_levels.min(s.mip_levels).max(1);
        let is_3d = s.desc.dimension == 4;
        let layers = d.array_layers.min(s.array_layers).max(1);
        let common_aspect = d.aspect & s.aspect;
        let ds_fmt_mismatch = (d.aspect | s.aspect)
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
            && d.vk_format != s.vk_format;
        if common_aspect.is_empty() || ds_fmt_mismatch {
            let src_aspect = if s.aspect.contains(vk::ImageAspectFlags::DEPTH) {
                vk::ImageAspectFlags::DEPTH
            } else if s.aspect.contains(vk::ImageAspectFlags::STENCIL) {
                vk::ImageAspectFlags::STENCIL
            } else {
                vk::ImageAspectFlags::COLOR
            };
            let dst_aspect = if d.aspect.contains(vk::ImageAspectFlags::DEPTH) {
                vk::ImageAspectFlags::DEPTH
            } else if d.aspect.contains(vk::ImageAspectFlags::STENCIL) {
                vk::ImageAspectFlags::STENCIL
            } else {
                vk::ImageAspectFlags::COLOR
            };
            let dims_valid = s.desc.dimension == d.desc.dimension
                && s.desc.sample_desc.count == d.desc.sample_desc.count
                && d.desc.width >= s.desc.width
                && d.desc.height >= s.desc.height
                && (!is_3d || d.desc.depth_or_array_size >= s.desc.depth_or_array_size);
            if self.device.has_maintenance8
                && slot.queue == QueueKind::Graphics
                && dims_valid
                && is_maintenance8_depth_color_compatible(
                    s.vk_format,
                    d.vk_format,
                    src_aspect,
                    dst_aspect,
                )
            {
                let mut regions = Vec::with_capacity(mips as usize);
                for mip in 0..mips {
                    let w = ((s.desc.width as u32) >> mip).max(1);
                    let h = (s.desc.height >> mip).max(1);
                    let depth = if is_3d {
                        (u32::from(s.desc.depth_or_array_size) >> mip).max(1)
                    } else {
                        1
                    };
                    regions.push(vk::ImageCopy {
                        src_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: src_aspect,
                            mip_level: mip,
                            base_array_layer: 0,
                            layer_count: layers,
                        },
                        src_offset: vk::Offset3D::default(),
                        dst_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: dst_aspect,
                            mip_level: mip,
                            base_array_layer: 0,
                            layer_count: layers,
                        },
                        dst_offset: vk::Offset3D::default(),
                        extent: vk::Extent3D {
                            width: w,
                            height: h,
                            depth,
                        },
                    });
                }
                crate::prof::inc_img_copies();
                let q_start = self
                    .prof
                    .begin_scope(slot.buf, slot.queue, slot.rendering_active);
                unsafe {
                    self.device.raw.cmd_copy_image(
                        slot.buf,
                        s.image,
                        vk::ImageLayout::GENERAL,
                        d.image,
                        vk::ImageLayout::GENERAL,
                        &regions,
                    );
                    let post = vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COPY)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(d.image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: dst_aspect,
                            base_mip_level: 0,
                            level_count: mips,
                            base_array_layer: 0,
                            layer_count: layers,
                        });
                    let dep = vk::DependencyInfo::default()
                        .image_memory_barriers(std::slice::from_ref(&post));
                    self.device.raw.cmd_pipeline_barrier2(slot.buf, &dep);
                }
                self.prof.end_scope(
                    slot.buf,
                    slot.queue,
                    slot.rendering_active,
                    q_start,
                    StampKind::CopyImg,
                    0,
                    mips,
                );
                return;
            }
            let bpp = depth_color_copy_bpp(s.vk_format, d.vk_format, src_aspect, dst_aspect);
            let mut src_regions = Vec::with_capacity(mips as usize);
            let mut dst_regions = Vec::with_capacity(mips as usize);
            let mut cursor = 0u64;
            for mip in 0..mips {
                let w = ((s.desc.width as u32) >> mip).max(1);
                let h = (s.desc.height >> mip).max(1);
                let depth = if is_3d {
                    (u32::from(s.desc.depth_or_array_size) >> mip).max(1)
                } else {
                    1
                };
                let offset = (cursor + 15) & !15;
                let bytes = u64::from(w) * u64::from(h) * u64::from(depth) * u64::from(layers) * bpp;
                let extent = vk::Extent3D {
                    width: w,
                    height: h,
                    depth,
                };
                src_regions.push(vk::BufferImageCopy {
                    buffer_offset: offset,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: src_aspect,
                        mip_level: mip,
                        base_array_layer: 0,
                        layer_count: layers,
                    },
                    image_offset: vk::Offset3D::default(),
                    image_extent: extent,
                });
                dst_regions.push(vk::BufferImageCopy {
                    buffer_offset: offset,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: dst_aspect,
                        mip_level: mip,
                        base_array_layer: 0,
                        layer_count: layers,
                    },
                    image_offset: vk::Offset3D::default(),
                    image_extent: extent,
                });
                cursor = offset + bytes;
            }
            crate::prof::inc_img_copies();
            crate::prof::inc_img_copies_staged();
            let q_start = self
                .prof
                .begin_scope(slot.buf, slot.queue, slot.rendering_active);
            self.copy_image_via_staging(
                &mut slot,
                s.image,
                &d,
                &src_regions,
                &dst_regions,
                cursor,
            );
            self.prof.end_scope(
                slot.buf,
                slot.queue,
                slot.rendering_active,
                q_start,
                StampKind::CopyImg,
                0,
                mips,
            );
            return;
        }
        let mut regions = Vec::with_capacity(mips as usize);
        for mip in 0..mips {
            let w = ((s.desc.width as u32) >> mip).max(1);
            let h = (s.desc.height >> mip).max(1);
            let depth = if is_3d {
                (u32::from(s.desc.depth_or_array_size) >> mip).max(1)
            } else {
                1
            };
            regions.push(vk::ImageCopy {
                src_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: common_aspect,
                    mip_level: mip,
                    base_array_layer: 0,
                    layer_count: layers,
                },
                src_offset: vk::Offset3D::default(),
                dst_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: common_aspect,
                    mip_level: mip,
                    base_array_layer: 0,
                    layer_count: layers,
                },
                dst_offset: vk::Offset3D::default(),
                extent: vk::Extent3D {
                    width: w,
                    height: h,
                    depth,
                },
            });
        }
        crate::prof::inc_img_copies();
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        unsafe {
            self.device.raw.cmd_copy_image(
                slot.buf,
                s.image,
                vk::ImageLayout::GENERAL,
                d.image,
                vk::ImageLayout::GENERAL,
                &regions,
            );
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::CopyImg,
            0,
            mips,
        );
    }

    pub fn cmd_copy_buffer_whole(&self, cmd: CmdListHandle, dst: BufferId, src: BufferId) {
        let (Some(d), Some(s)) = (
            self.resources.get_buffer(dst),
            self.resources.get_buffer(src),
        ) else {
            return;
        };
        let bytes = d.desc.width.min(s.desc.width);
        self.cmd_copy_buffer_region(cmd, dst, 0, src, 0, bytes);
    }

    pub fn cmd_copy_texture_region(
        &self,
        cmd: CmdListHandle,
        dst: &TextureCopyLocation,
        dst_xyz: [u32; 3],
        src: &TextureCopyLocation,
        src_box: Option<Box3d>,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if self.forbid_dedicated_copy_image_op(slot.queue, "cmd_copy_texture_region") {
            return;
        }
        self.end_rendering_slot(&mut slot);
        match (*dst, *src) {
            (
                TextureCopyLocation::SubresourceIndex {
                    image: dst_id,
                    subresource: dst_sub,
                },
                TextureCopyLocation::SubresourceIndex {
                    image: src_id,
                    subresource: src_sub,
                },
            ) => {
                let (Some(d), Some(s)) = (
                    self.resources.get_image(dst_id),
                    self.resources.get_image(src_id),
                ) else {
                    return;
                };
                let (d_mip, d_layer, d_aspect) = decode_subresource(&d, dst_sub);
                let (s_mip, s_layer, s_aspect) = decode_subresource(&s, src_sub);
                let (src_off, extent) = match src_box {
                    Some(b) => (
                        vk::Offset3D {
                            x: b.left as i32,
                            y: b.top as i32,
                            z: b.front as i32,
                        },
                        vk::Extent3D {
                            width: b.right.saturating_sub(b.left).max(1),
                            height: b.bottom.saturating_sub(b.top).max(1),
                            depth: b.back.saturating_sub(b.front).max(1),
                        },
                    ),
                    None => (
                        vk::Offset3D::default(),
                        vk::Extent3D {
                            width: ((s.desc.width as u32) >> s_mip).max(1),
                            height: (s.desc.height >> s_mip).max(1),
                            depth: if s.desc.dimension == 4 {
                                (u32::from(s.desc.depth_or_array_size) >> s_mip).max(1)
                            } else {
                                1
                            },
                        },
                    ),
                };
                let dst_off = vk::Offset3D {
                    x: dst_xyz[0] as i32,
                    y: dst_xyz[1] as i32,
                    z: dst_xyz[2] as i32,
                };
                let ds_fmt_mismatch = (d_aspect | s_aspect)
                    .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
                    && d.vk_format != s.vk_format;
                if (d_aspect & s_aspect).is_empty() || ds_fmt_mismatch {
                    let s_mip_w = ((s.desc.width as u32) >> s_mip).max(1);
                    let s_mip_h = (s.desc.height >> s_mip).max(1);
                    let s_mip_d = if s.desc.dimension == 4 {
                        (u32::from(s.desc.depth_or_array_size) >> s_mip).max(1)
                    } else {
                        1
                    };
                    let d_mip_w = ((d.desc.width as u32) >> d_mip).max(1);
                    let d_mip_h = (d.desc.height >> d_mip).max(1);
                    let d_mip_d = if d.desc.dimension == 4 {
                        (u32::from(d.desc.depth_or_array_size) >> d_mip).max(1)
                    } else {
                        1
                    };
                    let dims_valid = s.desc.dimension == d.desc.dimension
                        && s.desc.sample_desc.count == d.desc.sample_desc.count
                        && src_off.x >= 0
                        && src_off.y >= 0
                        && src_off.z >= 0
                        && dst_off.x >= 0
                        && dst_off.y >= 0
                        && dst_off.z >= 0
                        && (src_off.x as u32).saturating_add(extent.width) <= s_mip_w
                        && (src_off.y as u32).saturating_add(extent.height) <= s_mip_h
                        && (src_off.z as u32).saturating_add(extent.depth) <= s_mip_d
                        && (dst_off.x as u32).saturating_add(extent.width) <= d_mip_w
                        && (dst_off.y as u32).saturating_add(extent.height) <= d_mip_h
                        && (dst_off.z as u32).saturating_add(extent.depth) <= d_mip_d;
                    let can_maint8_direct = self.device.has_maintenance8
                        && slot.queue == QueueKind::Graphics
                        && dims_valid
                        && is_maintenance8_depth_color_compatible(
                            s.vk_format,
                            d.vk_format,
                            s_aspect,
                            d_aspect,
                        );
                    if !can_maint8_direct {
                        let bpp =
                            depth_color_copy_bpp(s.vk_format, d.vk_format, s_aspect, d_aspect);
                        let bytes = u64::from(extent.width)
                            * u64::from(extent.height)
                            * u64::from(extent.depth)
                            * bpp;
                        let src_region = vk::BufferImageCopy {
                            buffer_offset: 0,
                            buffer_row_length: 0,
                            buffer_image_height: 0,
                            image_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: s_aspect,
                                mip_level: s_mip,
                                base_array_layer: s_layer,
                                layer_count: 1,
                            },
                            image_offset: src_off,
                            image_extent: extent,
                        };
                        let dst_region = vk::BufferImageCopy {
                            buffer_offset: 0,
                            buffer_row_length: 0,
                            buffer_image_height: 0,
                            image_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: d_aspect,
                                mip_level: d_mip,
                                base_array_layer: d_layer,
                                layer_count: 1,
                            },
                            image_offset: dst_off,
                            image_extent: extent,
                        };
                        crate::prof::inc_img_copies();
                        crate::prof::inc_img_copies_staged();
                        let q_start = self
                            .prof
                            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
                        self.copy_image_via_staging(
                            &mut slot,
                            s.image,
                            &d,
                            std::slice::from_ref(&src_region),
                            std::slice::from_ref(&dst_region),
                            bytes,
                        );
                        self.prof.end_scope(
                            slot.buf,
                            slot.queue,
                            slot.rendering_active,
                            q_start,
                            StampKind::CopyImg,
                            0,
                            0,
                        );
                        return;
                    }
                }
                let region = vk::ImageCopy {
                    src_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: s_aspect,
                        mip_level: s_mip,
                        base_array_layer: s_layer,
                        layer_count: 1,
                    },
                    src_offset: src_off,
                    dst_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: d_aspect,
                        mip_level: d_mip,
                        base_array_layer: d_layer,
                        layer_count: 1,
                    },
                    dst_offset: dst_off,
                    extent,
                };
                crate::prof::inc_img_copies();
                let q_start = self
                    .prof
                    .begin_scope(slot.buf, slot.queue, slot.rendering_active);
                unsafe {
                    self.device.raw.cmd_copy_image(
                        slot.buf,
                        s.image,
                        vk::ImageLayout::GENERAL,
                        d.image,
                        vk::ImageLayout::GENERAL,
                        std::slice::from_ref(&region),
                    );
                    if s_aspect != d_aspect || ds_fmt_mismatch {
                        let post = vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::COPY)
                            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                            .old_layout(vk::ImageLayout::GENERAL)
                            .new_layout(vk::ImageLayout::GENERAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(d.image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: d_aspect,
                                base_mip_level: d_mip,
                                level_count: 1,
                                base_array_layer: d_layer,
                                layer_count: 1,
                            });
                        let dep = vk::DependencyInfo::default()
                            .image_memory_barriers(std::slice::from_ref(&post));
                        self.device.raw.cmd_pipeline_barrier2(slot.buf, &dep);
                    }
                }
                self.prof.end_scope(
                    slot.buf,
                    slot.queue,
                    slot.rendering_active,
                    q_start,
                    StampKind::CopyImg,
                    0,
                    0,
                );
            }
            (
                TextureCopyLocation::SubresourceIndex {
                    image: dst_id,
                    subresource: dst_sub,
                },
                TextureCopyLocation::PlacedFootprint {
                    buffer: src_id,
                    footprint,
                },
            ) => {
                let (Some(d), Some(s)) = (
                    self.resources.get_image(dst_id),
                    self.resources.get_buffer(src_id),
                ) else {
                    return;
                };
                let (mip, layer, aspect) = decode_subresource(&d, dst_sub);
                let (row_len, img_height, raw_extent, buf_offset) =
                    footprint_copy_params(&footprint, src_box, None);
                let mip_w = ((d.desc.width as u32) >> mip).max(1);
                let mip_h = (d.desc.height >> mip).max(1);
                let mip_d = if d.desc.dimension == 4 {
                    (u32::from(d.desc.depth_or_array_size) >> mip).max(1)
                } else {
                    1
                };
                let extent = vk::Extent3D {
                    width: raw_extent.width.min(mip_w.saturating_sub(dst_xyz[0]).max(1)),
                    height: raw_extent.height.min(mip_h.saturating_sub(dst_xyz[1]).max(1)),
                    depth: raw_extent.depth.min(mip_d.saturating_sub(dst_xyz[2]).max(1)),
                };
                let region = vk::BufferImageCopy {
                    buffer_offset: buf_offset,
                    buffer_row_length: row_len,
                    buffer_image_height: img_height,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: aspect,
                        mip_level: mip,
                        base_array_layer: layer,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D {
                        x: dst_xyz[0] as i32,
                        y: dst_xyz[1] as i32,
                        z: dst_xyz[2] as i32,
                    },
                    image_extent: extent,
                };
                crate::prof::inc_img_copies();
                let q_start = self
                    .prof
                    .begin_scope(slot.buf, slot.queue, slot.rendering_active);
                unsafe {
                    self.device.raw.cmd_copy_buffer_to_image(
                        slot.buf,
                        s.buffer,
                        d.image,
                        vk::ImageLayout::GENERAL,
                        std::slice::from_ref(&region),
                    );
                }
                self.prof.end_scope(
                    slot.buf,
                    slot.queue,
                    slot.rendering_active,
                    q_start,
                    StampKind::CopyImg,
                    0,
                    1,
                );
            }
            (
                TextureCopyLocation::PlacedFootprint {
                    buffer: dst_id,
                    footprint,
                },
                TextureCopyLocation::SubresourceIndex {
                    image: src_id,
                    subresource: src_sub,
                },
            ) => {
                let (Some(d), Some(s)) = (
                    self.resources.get_buffer(dst_id),
                    self.resources.get_image(src_id),
                ) else {
                    return;
                };
                let (mip, layer, aspect) = decode_subresource(&s, src_sub);
                let (row_len, img_height, raw_extent, buf_offset) =
                    footprint_copy_params(&footprint, None, Some((src_box, dst_xyz)));
                let img_off = match src_box {
                    Some(b) => vk::Offset3D {
                        x: b.left as i32,
                        y: b.top as i32,
                        z: b.front as i32,
                    },
                    None => vk::Offset3D::default(),
                };
                let mip_w = ((s.desc.width as u32) >> mip).max(1);
                let mip_h = (s.desc.height >> mip).max(1);
                let mip_d = if s.desc.dimension == 4 {
                    (u32::from(s.desc.depth_or_array_size) >> mip).max(1)
                } else {
                    1
                };
                let extent = vk::Extent3D {
                    width: raw_extent
                        .width
                        .min(mip_w.saturating_sub(img_off.x.max(0) as u32).max(1)),
                    height: raw_extent
                        .height
                        .min(mip_h.saturating_sub(img_off.y.max(0) as u32).max(1)),
                    depth: raw_extent
                        .depth
                        .min(mip_d.saturating_sub(img_off.z.max(0) as u32).max(1)),
                };
                let region = vk::BufferImageCopy {
                    buffer_offset: buf_offset,
                    buffer_row_length: row_len,
                    buffer_image_height: img_height,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: aspect,
                        mip_level: mip,
                        base_array_layer: layer,
                        layer_count: 1,
                    },
                    image_offset: img_off,
                    image_extent: extent,
                };
                crate::prof::inc_img_copies();
                let q_start = self
                    .prof
                    .begin_scope(slot.buf, slot.queue, slot.rendering_active);
                unsafe {
                    self.device.raw.cmd_copy_image_to_buffer(
                        slot.buf,
                        s.image,
                        vk::ImageLayout::GENERAL,
                        d.buffer,
                        std::slice::from_ref(&region),
                    );
                }
                self.prof.end_scope(
                    slot.buf,
                    slot.queue,
                    slot.rendering_active,
                    q_start,
                    StampKind::CopyImg,
                    0,
                    2,
                );
            }
            (
                TextureCopyLocation::PlacedFootprint { .. },
                TextureCopyLocation::PlacedFootprint { .. },
            ) => {}
        }
    }

    pub fn cmd_resolve_subresource(
        &self,
        cmd: CmdListHandle,
        dst: ImageId,
        dst_sub: u32,
        src: ImageId,
        src_sub: u32,
        _format: DxgiFormat,
    ) {
        let (Some(d), Some(s)) = (self.resources.get_image(dst), self.resources.get_image(src))
        else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        let (d_mip, d_layer, d_aspect) = decode_subresource(&d, dst_sub);
        let (s_mip, s_layer, s_aspect) = decode_subresource(&s, src_sub);
        let region = vk::ImageResolve {
            src_subresource: vk::ImageSubresourceLayers {
                aspect_mask: s_aspect,
                mip_level: s_mip,
                base_array_layer: s_layer,
                layer_count: 1,
            },
            src_offset: vk::Offset3D::default(),
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: d_aspect,
                mip_level: d_mip,
                base_array_layer: d_layer,
                layer_count: 1,
            },
            dst_offset: vk::Offset3D::default(),
            extent: vk::Extent3D {
                width: ((d.desc.width as u32) >> d_mip).max(1),
                height: (d.desc.height >> d_mip).max(1),
                depth: 1,
            },
        };
        unsafe {
            self.device.raw.cmd_resolve_image(
                slot.buf,
                s.image,
                vk::ImageLayout::GENERAL,
                d.image,
                vk::ImageLayout::GENERAL,
                std::slice::from_ref(&region),
            );
        }
    }

    pub fn cmd_write_buffer_immediate(
        &self,
        cmd: CmdListHandle,
        buffer: BufferId,
        offset: u64,
        value: u32,
        bottom_of_pipe: bool,
    ) {
        let Some(entry) = self.resources.get_buffer(buffer) else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        if bottom_of_pipe {
            let barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE);
            let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
            unsafe {
                self.device.raw.cmd_pipeline_barrier2(slot.buf, &dep);
            }
        }
        unsafe {
            self.device
                .raw
                .cmd_fill_buffer(slot.buf, entry.buffer, offset, 4, value);
        }
    }

    pub fn cmd_begin_query(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        index: u32,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if slot.queue == QueueKind::Copy {
            return;
        }
        let Some((vk_pool, _, needs_reset)) = self.timing.mark_and_needs_reset(pool, index) else {
            return;
        };
        slot.written_queries.push((pool, index));
        if needs_reset {
            self.end_rendering_slot(&mut slot);
            unsafe {
                self.device
                    .raw
                    .cmd_reset_query_pool(slot.buf, vk_pool, index, 1);
            }
        }
        let flags = match kind {
            QueryKind::Occlusion => vk::QueryControlFlags::PRECISE,
            _ => vk::QueryControlFlags::empty(),
        };
        if matches!(kind, QueryKind::Occlusion | QueryKind::BinaryOcclusion) {
            if slot.rendering_active {
                unsafe {
                    self.device
                        .raw
                        .cmd_begin_query(slot.buf, vk_pool, index, flags);
                }
                slot.active_occlusion = Some((vk_pool, index, flags, true));
            } else {
                slot.active_occlusion = Some((vk_pool, index, flags, false));
            }
            return;
        }
        unsafe {
            self.device
                .raw
                .cmd_begin_query(slot.buf, vk_pool, index, flags);
        }
    }

    pub fn cmd_end_query(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        index: u32,
    ) {
        let Some((vk_pool, _)) = self.timing.get_pool(pool) else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if slot.queue == QueueKind::Copy {
            return;
        }
        if matches!(kind, QueryKind::Occlusion | QueryKind::BinaryOcclusion) {
            if let Some((q_pool, q_idx, _, begun)) = slot.active_occlusion
                && q_pool == vk_pool
                && q_idx == index
            {
                slot.active_occlusion = None;
                if begun {
                    unsafe {
                        self.device.raw.cmd_end_query(slot.buf, vk_pool, index);
                    }
                }
            }
            return;
        }
        unsafe {
            self.device.raw.cmd_end_query(slot.buf, vk_pool, index);
        }
    }

    pub fn cmd_write_timestamp(&self, cmd: CmdListHandle, pool: QueryPoolHandle, index: u32) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if slot.queue == QueueKind::Copy {
            return;
        }
        let Some((vk_pool, _, needs_reset)) = self.timing.mark_and_needs_reset(pool, index) else {
            return;
        };
        slot.written_queries.push((pool, index));
        if needs_reset {
            self.end_rendering_slot(&mut slot);
            unsafe {
                self.device
                    .raw
                    .cmd_reset_query_pool(slot.buf, vk_pool, index, 1);
            }
        }
        unsafe {
            self.device.raw.cmd_write_timestamp2(
                slot.buf,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                vk_pool,
                index,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_resolve_query_data(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        _kind: QueryKind,
        start: u32,
        count: u32,
        dst: BufferId,
        dst_offset: u64,
    ) {
        if count == 0 {
            return;
        }
        let Some(dst_entry) = self.resources.get_buffer(dst) else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if slot.queue == QueueKind::Copy {
            return;
        }
        let Some((vk_pool, seq)) = self.timing.record_resolve(pool, start, count) else {
            return;
        };
        self.end_rendering_slot(&mut slot);
        self.emit_slot_breadcrumb(&slot, &format!("cmd_end({:?})", slot.queue));
        unsafe {
            self.device.raw.cmd_copy_query_pool_results(
                slot.buf,
                vk_pool,
                start,
                count,
                dst_entry.buffer,
                dst_offset,
                8,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            );
        }
        if self.device.host_query_reset() {
            slot.resolved_queries.push((pool, start, count, seq));
        }
    }

    pub fn cmd_begin_event(&self, cmd: CmdListHandle, name: &str) {
        let Some(ext) = self.device.ext_debug_utils.as_ref() else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let Ok(cstr) = CString::new(name) else {
            return;
        };
        let slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let label = vk::DebugUtilsLabelEXT::default().label_name(&cstr);
        unsafe {
            ext.cmd_begin_debug_utils_label(slot.buf, &label);
        }
    }

    pub fn cmd_end_event(&self, cmd: CmdListHandle) {
        let Some(ext) = self.device.ext_debug_utils.as_ref() else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            ext.cmd_end_debug_utils_label(slot.buf);
        }
    }

    pub fn cmd_set_marker(&self, cmd: CmdListHandle, name: &str) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if !slot.is_open {
            return;
        }
        self.emit_slot_breadcrumb(&slot, name);
        let Some(ext) = self.device.ext_debug_utils.as_ref() else {
            return;
        };
        let Ok(cstr) = CString::new(name) else {
            return;
        };
        let label = vk::DebugUtilsLabelEXT::default().label_name(&cstr);
        unsafe {
            ext.cmd_insert_debug_utils_label(slot.buf, &label);
        }
    }

    pub fn cmd_clamp_indirect(
        &self,
        cmd: CmdListHandle,
        params: &IndirectClampParams,
        src_args_va: u64,
        count_va: u64,
        dst_args_va: u64,
        budget_va: u64,
    ) {
        let needs_count = (params.has_count & 1) != 0;
        if src_args_va == 0 || dst_args_va == 0 || budget_va == 0 || (needs_count && count_va == 0)
        {
            self.warn_limited(format_args!(
                "skipping cmd_clamp_indirect: zero GPU VA (src={src_args_va:#x}, count={count_va:#x}, dst={dst_args_va:#x}, budget={budget_va:#x}, has_count={:#x})",
                params.has_count
            ));
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        let pre_clamp = vk::MemoryBarrier2::default()
            .src_stage_mask(
                vk::PipelineStageFlags2::ALL_GRAPHICS
                    | vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::TRANSFER,
            )
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
        let pre_dep =
            vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&pre_clamp));
        crate::prof::inc_clamps_explicit();
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(slot.buf, &pre_dep);
        }
        self.shaders.dispatch_indirect_clamp(
            slot.buf,
            params,
            src_args_va,
            count_va,
            dst_args_va,
            budget_va,
        );
        let comp_to_ind = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(
                vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMPUTE_SHADER,
            )
            .dst_access_mask(
                vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::SHADER_READ,
            );
        let dep =
            vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&comp_to_ind));
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(slot.buf, &dep);
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::ClampExplicit,
            0,
            params.records,
        );
    }

    pub fn cmd_card_compare(&self, cmd: CmdListHandle, desc: &CardComparePassDesc) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders.dispatch_card_compare(slot.buf, desc);
    }

    pub fn cmd_card_fetch(&self, cmd: CmdListHandle, desc: &CardFetchPassDesc) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders.dispatch_card_fetch(slot.buf, desc);
    }

    pub fn cmd_draw_depth_plane(
        &self,
        cmd: CmdListHandle,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
    ) {
        self.cmd_draw_depth_plane_sub(
            cmd,
            twin,
            depth,
            depth_format,
            sixteen_bit_steps,
            0,
            u32::MAX,
            0,
            u32::MAX,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_draw_depth_plane_sub(
        &self,
        cmd: CmdListHandle,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
        first_mip: u32,
        mip_count: u32,
        first_slice: u32,
        slice_count: u32,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders.draw_depth_plane_sub(
            slot.buf,
            &self.resources,
            twin,
            depth,
            depth_format,
            sixteen_bit_steps,
            first_mip,
            mip_count,
            first_slice,
            slice_count,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_present_plane(
        &self,
        cmd: CmdListHandle,
        back: ImageId,
        back_size: [u32; 2],
        back_format: DxgiFormat,
        src: ImageId,
        src_format: DxgiFormat,
        blend: bool,
        exposure_mul: f32,
        paper_white_nits: f32,
        flags: u32,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders.draw_present_plane(
            slot.buf,
            &self.resources,
            back,
            back_size,
            back_format,
            src,
            src_format,
            blend,
            exposure_mul,
            paper_white_nits,
            flags,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_nis_sharpen(
        &self,
        cmd: CmdListHandle,
        src: ImageId,
        dst: ImageId,
        format: DxgiFormat,
        config_words: &[u32; 28],
        width: u32,
        height: u32,
        hdr: bool,
    ) -> BackendResult<()> {
        let slot_arc = self
            .get_slot(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders.dispatch_nis_sharpen(
            slot.buf,
            &self.resources,
            src,
            dst,
            format,
            config_words,
            width,
            height,
            hdr,
        )
    }

    pub fn cmd_rt_decode_indices(
        &self,
        cmd: CmdListHandle,
        triangles: u32,
        swap: bool,
        bias: u32,
        src_va: u64,
        dst_va: u64,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders
            .dispatch_rt_decode_indices(slot.buf, triangles, swap, bias, src_va, dst_va);
    }

    pub fn cmd_rt_decode_positions(
        &self,
        cmd: CmdListHandle,
        vertices: u32,
        stride: u32,
        header_va: u64,
        src_va: u64,
        dst_va: u64,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders
            .dispatch_rt_decode_positions(slot.buf, vertices, stride, header_va, src_va, dst_va);
    }

    pub fn cmd_rt_build_instances(&self, cmd: CmdListHandle, params: &RtInstancesPassDesc) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders.dispatch_rt_build_instances(slot.buf, params);
    }

    pub fn cmd_rt_copy_triangles(&self, cmd: CmdListHandle, params: &RtTrianglesPassDesc) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders.dispatch_rt_copy_triangles(slot.buf, params);
    }

    pub fn cmd_rt_copy_pool(
        &self,
        cmd: CmdListHandle,
        dst_offset: u32,
        src_offset: u32,
        dwords: u32,
        pool_va: u64,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        slot.invalidate_bindings();
        self.shaders
            .dispatch_rt_copy_pool(slot.buf, dst_offset, src_offset, dwords, pool_va);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_build_accel_struct(
        &self,
        cmd: CmdListHandle,
        dst: AccelStructHandle,
        src: Option<AccelStructHandle>,
        inputs: &AccelStructInputs,
        flags: u32,
        scratch_va: u64,
        postbuild: Option<(BufferId, u64)>,
    ) {
        if self.device.ext_accel_struct.is_none() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        let as_kind = match inputs {
            AccelStructInputs::TopLevel { .. } => {
                crate::prof::inc_tlas_builds();
                StampKind::TlasBuild
            }
            AccelStructInputs::BottomLevel { .. } => {
                crate::prof::inc_blas_builds();
                StampKind::BlasBuild
            }
        };
        let q_build = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        self.rt
            .cmd_build_accel_struct(slot.buf, dst, src, inputs, flags, scratch_va, None);
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_build,
            as_kind,
            0,
            0,
        );
        if let Some((post_buf, post_offset)) = postbuild {
            crate::prof::inc_as_queries();
            let q_qry = self
                .prof
                .begin_scope(slot.buf, slot.queue, slot.rendering_active);
            self.rt.cmd_emit_accel_struct_postbuild_info(
                slot.buf,
                dst,
                RtPostbuildInfoKind::CompactedSize,
                post_buf,
                post_offset,
            );
            self.prof.end_scope(
                slot.buf,
                slot.queue,
                slot.rendering_active,
                q_qry,
                StampKind::AsQuery,
                0,
                0,
            );
        }
    }

    pub fn cmd_copy_accel_struct(
        &self,
        cmd: CmdListHandle,
        dst: AccelStructHandle,
        src: AccelStructHandle,
        mode: AccelStructCopyMode,
    ) {
        if self.device.ext_accel_struct.is_none() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        crate::prof::inc_as_copies();
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        self.rt.cmd_copy_accel_struct(slot.buf, dst, src, mode);
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::AsCopy,
            0,
            0,
        );
    }

    pub fn cmd_emit_accel_struct_postbuild_info(
        &self,
        cmd: CmdListHandle,
        accel: AccelStructHandle,
        kind: RtPostbuildInfoKind,
        dst: BufferId,
        dst_offset: u64,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        crate::prof::inc_as_queries();
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        self.rt
            .cmd_emit_accel_struct_postbuild_info(slot.buf, accel, kind, dst, dst_offset);
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::AsQuery,
            0,
            0,
        );
    }
    fn ensure_dispatch_scratch(
        &self,
        slot: &mut CmdListSlot,
        need_bytes: u64,
    ) -> Option<(super::resource::VkBufferEntry, u64)> {
        let off = slot.dispatch_scratch_cursor;
        if let Some((buf_id, cap)) = slot.dispatch_scratch
            && off.saturating_add(need_bytes) <= cap
            && let Some(entry) = self.resources.get_buffer(buf_id)
        {
            slot.dispatch_scratch_cursor = off + need_bytes;
            return Some((entry, off));
        }
        let alloc_bytes = off.saturating_add(need_bytes).max(4096).next_power_of_two();
        let new_id = self
            .resources
            .create_buffer_no_zero(MemoryKind::Card, MemoryPool::Copies, alloc_bytes, true, false)
            .ok()?;
        if let Some((old_id, _)) = slot.dispatch_scratch.replace((new_id, alloc_bytes)) {
            slot.retired_buffers.push(old_id);
        }
        slot.dispatch_scratch_cursor = need_bytes;
        self.resources.get_buffer(new_id).map(|e| (e, 0))
    }

    fn ensure_dispatch_budget(
        &self,
        slot: &mut CmdListSlot,
    ) -> Option<super::resource::VkBufferEntry> {
        if let Some(buf_id) = slot.dispatch_budget
            && let Some(entry) = self.resources.get_buffer(buf_id)
        {
            return Some(entry);
        }
        let new_id = self
            .resources
            .create_buffer_no_zero(MemoryKind::Card, MemoryPool::Copies, 64, true, false)
            .ok()?;
        slot.dispatch_budget = Some(new_id);
        slot.dispatch_budget_zeroed = false;
        self.resources.get_buffer(new_id)
    }
}

impl Drop for CmdManager {
    fn drop(&mut self) {
        let has_deferred = self
            .pool_cache
            .lock()
            .map(|c| !c.deferred.is_empty())
            .unwrap_or(false);
        let has_init_in_flight = self
            .init_state
            .lock()
            .map(|s| !s.in_flight.is_empty())
            .unwrap_or(false);
        if has_deferred || has_init_in_flight {
            self.device.wait_idle();
        }
        let all = self.lists.drain_all();
        for slot_arc in all {
            let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(idx) = slot.frame_set.take() {
                self.descriptors.release_pinned_set(idx, None);
            }
            if !slot.written_queries.is_empty() {
                let written = std::mem::take(&mut slot.written_queries);
                self.timing.cancel_written(&written);
            }
            if !slot.resolved_queries.is_empty() {
                let resolved = std::mem::take(&mut slot.resolved_queries);
                self.timing.cancel_resolved(&resolved);
            }
            for old_buf in slot.retired_buffers.drain(..) {
                self.resources.destroy_buffer(old_buf);
            }
            if let Some((buf_id, _)) = slot.dispatch_scratch.take() {
                self.resources.destroy_buffer(buf_id);
            }
            if let Some(buf_id) = slot.dispatch_budget.take() {
                self.resources.destroy_buffer(buf_id);
            }
            unsafe {
                self.device.raw.destroy_command_pool(slot.pool, None);
            }
        }
        let (deferred, free_bundles) = {
            if let Ok(mut cache) = self.pool_cache.lock() {
                let d: Vec<DeferredCmdRetire> = cache.deferred.drain(..).collect();
                let mut f = Vec::new();
                for bucket in &mut cache.free {
                    f.extend(bucket.drain(..));
                }
                (d, f)
            } else {
                (Vec::new(), Vec::new())
            }
        };
        for item in deferred {
            for buf_id in item.buffers {
                self.resources.destroy_buffer(buf_id);
            }
            self.destroy_pool_bundle(item.bundle);
        }
        for bundle in free_bundles {
            self.destroy_pool_bundle(bundle);
        }
        if let Ok(mut state) = self.init_state.lock() {
            for (_, pool, _) in state.in_flight.drain(..) {
                unsafe {
                    self.device.raw.destroy_command_pool(pool, None);
                }
            }
            for (pool, _) in state.free.drain(..) {
                unsafe {
                    self.device.raw.destroy_command_pool(pool, None);
                }
            }
            self.device.destroy_fence(state.fence);
            for f in state.fallback_fences {
                self.device.destroy_fence(f);
            }
        }
    }
}

fn clamp_clear_rects(rects: &[Rect], extent: vk::Extent2D, layer_count: u32) -> Vec<vk::ClearRect> {
    let max_w = extent.width as i32;
    let max_h = extent.height as i32;
    rects
        .iter()
        .filter_map(|r| {
            let x0 = r.left.clamp(0, max_w);
            let y0 = r.top.clamp(0, max_h);
            let x1 = r.right.clamp(x0, max_w);
            let y1 = r.bottom.clamp(y0, max_h);
            let w = (x1 - x0) as u32;
            let h = (y1 - y0) as u32;
            if w == 0 || h == 0 {
                return None;
            }
            Some(vk::ClearRect {
                rect: vk::Rect2D {
                    offset: vk::Offset2D { x: x0, y: y0 },
                    extent: vk::Extent2D {
                        width: w,
                        height: h,
                    },
                },
                base_array_layer: 0,
                layer_count,
            })
        })
        .collect()
}

fn is_strip_topology(topology: u32) -> bool {
    matches!(
        PrimitiveTopology(topology),
        PrimitiveTopology::LINESTRIP
            | PrimitiveTopology::TRIANGLESTRIP
            | PrimitiveTopology::LINESTRIP_ADJ
            | PrimitiveTopology::TRIANGLESTRIP_ADJ
    )
}

fn mip_extent(width: u32, height: u32, mip: u32) -> vk::Extent2D {
    vk::Extent2D {
        width: (width >> mip).max(1),
        height: (height >> mip).max(1),
    }
}

fn resolve_layer_count(array_size: u32, first_slice: u32, total_layers: u32) -> u32 {
    let avail = total_layers.saturating_sub(first_slice).max(1);
    if array_size == 0 || array_size == u32::MAX {
        avail
    } else {
        array_size.min(avail).max(1)
    }
}

fn rtv_view_type(
    dim: u32,
    array_size: u32,
    first_slice: u32,
    total_layers: u32,
) -> (vk::ImageViewType, u32) {
    let layers = resolve_layer_count(array_size, first_slice, total_layers);
    match dim {
        2 => (vk::ImageViewType::TYPE_1D, 1),
        3 => (vk::ImageViewType::TYPE_1D_ARRAY, layers),
        5 | 7 => (vk::ImageViewType::TYPE_2D_ARRAY, layers),
        8 => (vk::ImageViewType::TYPE_2D_ARRAY, layers),
        _ => (vk::ImageViewType::TYPE_2D, 1),
    }
}

fn dsv_view_type(
    dim: u32,
    array_size: u32,
    first_slice: u32,
    total_layers: u32,
) -> (vk::ImageViewType, u32) {
    let layers = resolve_layer_count(array_size, first_slice, total_layers);
    match dim {
        1 => (vk::ImageViewType::TYPE_1D, 1),
        2 => (vk::ImageViewType::TYPE_1D_ARRAY, layers),
        4 | 6 => (vk::ImageViewType::TYPE_2D_ARRAY, layers),
        _ => (vk::ImageViewType::TYPE_2D, 1),
    }
}

fn map_topology(topology: u32) -> vk::PrimitiveTopology {
    match PrimitiveTopology(topology) {
        PrimitiveTopology::POINTLIST => vk::PrimitiveTopology::POINT_LIST,
        PrimitiveTopology::LINELIST => vk::PrimitiveTopology::LINE_LIST,
        PrimitiveTopology::LINESTRIP => vk::PrimitiveTopology::LINE_STRIP,
        PrimitiveTopology::TRIANGLESTRIP => vk::PrimitiveTopology::TRIANGLE_STRIP,
        PrimitiveTopology::LINELIST_ADJ => vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY,
        PrimitiveTopology::LINESTRIP_ADJ => vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY,
        PrimitiveTopology::TRIANGLELIST_ADJ => vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY,
        PrimitiveTopology::TRIANGLESTRIP_ADJ => {
            vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY
        }
        _ => vk::PrimitiveTopology::TRIANGLE_LIST,
    }
}

fn map_sync(sync: u32, has_mesh: bool, has_accel: bool) -> vk::PipelineStageFlags2 {
    if sync == 0 {
        return vk::PipelineStageFlags2::NONE;
    }
    let mut out = vk::PipelineStageFlags2::empty();
    if (sync & BarrierSync::ALL.0) != 0 {
        out |= vk::PipelineStageFlags2::ALL_COMMANDS;
    }
    if (sync & BarrierSync::DRAW.0) != 0 {
        out |= vk::PipelineStageFlags2::ALL_GRAPHICS;
    }
    if (sync & BarrierSync::INDEX_INPUT.0) != 0 {
        out |= vk::PipelineStageFlags2::INDEX_INPUT;
    }
    if (sync & BarrierSync::VERTEX_SHADING.0) != 0 {
        out |= vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT;
        if has_mesh {
            out |= vk::PipelineStageFlags2::TASK_SHADER_EXT
                | vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
    }
    if (sync & BarrierSync::PIXEL_SHADING.0) != 0 {
        out |= vk::PipelineStageFlags2::FRAGMENT_SHADER;
    }
    if (sync & BarrierSync::DEPTH_STENCIL.0) != 0 {
        out |= vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
    }
    if (sync & BarrierSync::RENDER_TARGET.0) != 0 {
        out |= vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
    }
    if (sync & BarrierSync::COMPUTE_SHADING.0) != 0 {
        out |= vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if (sync & BarrierSync::RAYTRACING.0) != 0 {
        out |= vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER;
        if has_mesh {
            out |= vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
    }
    if (sync & BarrierSync::COPY.0) != 0 {
        out |= vk::PipelineStageFlags2::COPY;
    }
    if (sync & BarrierSync::RESOLVE.0) != 0 {
        out |= vk::PipelineStageFlags2::RESOLVE;
    }
    if (sync & BarrierSync::EXECUTE_INDIRECT.0) != 0 {
        out |= vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if (sync & BarrierSync::ALL_SHADING.0) != 0 {
        out |= vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if (sync & BarrierSync::NON_PIXEL_SHADING.0) != 0 {
        out |= vk::PipelineStageFlags2::VERTEX_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER;
        if has_mesh {
            out |= vk::PipelineStageFlags2::TASK_SHADER_EXT
                | vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
    }
    if (sync & (BarrierSync::BUILD_RTAS.0 | BarrierSync::EMIT_RTAS_POSTBUILD_INFO.0)) != 0 {
        out |= if has_accel {
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
        } else {
            vk::PipelineStageFlags2::COMPUTE_SHADER
        };
    }
    if (sync & BarrierSync::COPY_RTAS.0) != 0 {
        out |= if has_accel {
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
        } else {
            vk::PipelineStageFlags2::COPY
        };
    }
    if (sync & BarrierSync::CLEAR_UNORDERED_ACCESS_VIEW.0) != 0 {
        out |= vk::PipelineStageFlags2::CLEAR | vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if out.is_empty() {
        vk::PipelineStageFlags2::ALL_COMMANDS
    } else {
        out
    }
}

fn map_access(access: u32, sync: u32, has_accel: bool) -> vk::AccessFlags2 {
    if (access & BarrierAccess::NO_ACCESS.0) != 0 || sync == 0 {
        return vk::AccessFlags2::NONE;
    }
    if access == BarrierAccess::COMMON.0 {
        return vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    }
    let mut out = vk::AccessFlags2::empty();
    if (access & BarrierAccess::VERTEX_BUFFER.0) != 0 {
        out |= vk::AccessFlags2::VERTEX_ATTRIBUTE_READ;
    }
    if (access & BarrierAccess::CONSTANT_BUFFER.0) != 0 {
        out |= vk::AccessFlags2::UNIFORM_READ | vk::AccessFlags2::SHADER_READ;
    }
    if (access & BarrierAccess::INDEX_BUFFER.0) != 0 {
        out |= vk::AccessFlags2::INDEX_READ;
    }
    if (access & BarrierAccess::RENDER_TARGET.0) != 0 {
        out |= vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;
    }
    if (access & BarrierAccess::UNORDERED_ACCESS.0) != 0 {
        out |= vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE;
    }
    if (access & BarrierAccess::DEPTH_STENCIL_WRITE.0) != 0 {
        out |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
    }
    if (access & BarrierAccess::DEPTH_STENCIL_READ.0) != 0 {
        out |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ;
    }
    if (access & BarrierAccess::SHADER_RESOURCE.0) != 0 {
        out |= vk::AccessFlags2::SHADER_READ;
    }
    if (access & BarrierAccess::INDIRECT_ARGUMENT.0) != 0 {
        out |= vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::SHADER_READ;
    }
    if (access & BarrierAccess::COPY_DEST.0) != 0 {
        out |= vk::AccessFlags2::TRANSFER_WRITE;
    }
    if (access & BarrierAccess::COPY_SOURCE.0) != 0 {
        out |= vk::AccessFlags2::TRANSFER_READ;
    }
    if (access & BarrierAccess::RESOLVE_DEST.0) != 0 {
        out |= vk::AccessFlags2::TRANSFER_WRITE;
    }
    if (access & BarrierAccess::RESOLVE_SOURCE.0) != 0 {
        out |= vk::AccessFlags2::TRANSFER_READ;
    }
    if has_accel && (access & BarrierAccess::RTAS_READ.0) != 0 {
        out |= vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR;
    }
    if has_accel && (access & BarrierAccess::RTAS_WRITE.0) != 0 {
        out |= vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
    }
    out
}

fn map_layout(layout: u32, is_swapchain: bool, is_new: bool) -> vk::ImageLayout {
    let mapped = match BarrierLayout(layout) {
        BarrierLayout::UNDEFINED if is_swapchain => vk::ImageLayout::UNDEFINED,
        BarrierLayout::DISPLAYED if is_swapchain => vk::ImageLayout::PRESENT_SRC_KHR,
        BarrierLayout::PRESENT if is_swapchain => vk::ImageLayout::PRESENT_SRC_KHR,
        _ => vk::ImageLayout::GENERAL,
    };
    if is_new && mapped == vk::ImageLayout::UNDEFINED {
        vk::ImageLayout::GENERAL
    } else {
        mapped
    }
}

fn mask_for_queue(
    stage: vk::PipelineStageFlags2,
    access: vk::AccessFlags2,
    is_copy: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    if !is_copy {
        return (stage, access);
    }
    let allowed_stages = vk::PipelineStageFlags2::TRANSFER
        | vk::PipelineStageFlags2::COPY
        | vk::PipelineStageFlags2::ALL_COMMANDS;
    let allowed_access = vk::AccessFlags2::TRANSFER_READ
        | vk::AccessFlags2::TRANSFER_WRITE
        | vk::AccessFlags2::MEMORY_READ
        | vk::AccessFlags2::MEMORY_WRITE;
    let s = stage & allowed_stages;
    let a = access & allowed_access;
    let out_stage = if stage != vk::PipelineStageFlags2::NONE && s.is_empty() {
        vk::PipelineStageFlags2::TRANSFER
    } else {
        s
    };
    let out_access = if out_stage == vk::PipelineStageFlags2::NONE {
        vk::AccessFlags2::NONE
    } else {
        a
    };
    (out_stage, out_access)
}

fn legacy_state_to_vk(
    state: u32,
    is_swapchain: bool,
    has_mesh: bool,
    has_accel: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout) {
    if state == ResourceState::COMMON.0 {
        return (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            if is_swapchain {
                vk::ImageLayout::PRESENT_SRC_KHR
            } else {
                vk::ImageLayout::GENERAL
            },
        );
    }
    let mut stage = vk::PipelineStageFlags2::empty();
    let mut access = vk::AccessFlags2::empty();
    if (state & ResourceState::RENDER_TARGET.0) != 0 {
        stage |= vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
        access |=
            vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;
    }
    if (state & ResourceState::UNORDERED_ACCESS.0) != 0 {
        stage |= vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER;
        access |= vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE;
    }
    if (state & ResourceState::DEPTH_WRITE.0) != 0 {
        stage |= vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
        access |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
    }
    if (state & ResourceState::DEPTH_READ.0) != 0 {
        stage |= vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
        access |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ;
    }
    if (state & ResourceState::COPY_DEST.0) != 0 {
        stage |= vk::PipelineStageFlags2::COPY;
        access |= vk::AccessFlags2::TRANSFER_WRITE;
    }
    if (state & ResourceState::COPY_SOURCE.0) != 0 {
        stage |= vk::PipelineStageFlags2::COPY;
        access |= vk::AccessFlags2::TRANSFER_READ;
    }
    if (state & ResourceState::RESOLVE_DEST.0) != 0 {
        stage |= vk::PipelineStageFlags2::RESOLVE;
        access |= vk::AccessFlags2::TRANSFER_WRITE;
    }
    if (state & ResourceState::RESOLVE_SOURCE.0) != 0 {
        stage |= vk::PipelineStageFlags2::RESOLVE;
        access |= vk::AccessFlags2::TRANSFER_READ;
    }
    if (state & ResourceState::PIXEL_SHADER_RESOURCE.0) != 0 {
        stage |= vk::PipelineStageFlags2::FRAGMENT_SHADER;
        access |= vk::AccessFlags2::SHADER_READ;
    }
    if (state & ResourceState::NON_PIXEL_SHADER_RESOURCE.0) != 0 {
        stage |= vk::PipelineStageFlags2::VERTEX_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER;
        if has_mesh {
            stage |= vk::PipelineStageFlags2::TASK_SHADER_EXT
                | vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
        access |= vk::AccessFlags2::SHADER_READ;
    }
    if (state & ResourceState::INDIRECT_ARGUMENT.0) != 0 {
        stage |= vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMPUTE_SHADER;
        access |= vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::SHADER_READ;
    }
    if (state & ResourceState::VERTEX_AND_CONSTANT_BUFFER.0) != 0 {
        stage |= vk::PipelineStageFlags2::VERTEX_INPUT
            | vk::PipelineStageFlags2::ALL_GRAPHICS
            | vk::PipelineStageFlags2::COMPUTE_SHADER;
        access |= vk::AccessFlags2::VERTEX_ATTRIBUTE_READ
            | vk::AccessFlags2::UNIFORM_READ
            | vk::AccessFlags2::SHADER_READ;
    }
    if (state & ResourceState::INDEX_BUFFER.0) != 0 {
        stage |= vk::PipelineStageFlags2::INDEX_INPUT;
        access |= vk::AccessFlags2::INDEX_READ;
    }
    if (state & ResourceState::RAYTRACING_ACCELERATION_STRUCTURE.0) != 0 {
        stage |= vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER;
        if has_accel {
            stage |= vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
            access |= vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
        }
    }
    if stage.is_empty() {
        stage = vk::PipelineStageFlags2::ALL_COMMANDS;
    }
    (stage, access, vk::ImageLayout::GENERAL)
}

fn subresource_range_from_barrier(
    sub: [u32; 6],
    aspect: vk::ImageAspectFlags,
    mips: u32,
    layers: u32,
) -> vk::ImageSubresourceRange {
    if sub[1] == 0 {
        let idx = sub[0];
        if idx == u32::MAX {
            return vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: mips,
                base_array_layer: 0,
                layer_count: layers,
            };
        }
        let plane = idx / (mips * layers).max(1);
        let rem = idx % (mips * layers).max(1);
        let layer = rem / mips.max(1);
        let mip = rem % mips.max(1);
        let plane_aspect = select_plane_aspect(aspect, plane, 1);
        return vk::ImageSubresourceRange {
            aspect_mask: plane_aspect,
            base_mip_level: mip,
            level_count: 1,
            base_array_layer: layer,
            layer_count: 1,
        };
    }
    let level_count = if sub[1] == u32::MAX {
        mips.saturating_sub(sub[0]).max(1)
    } else {
        sub[1].min(mips.saturating_sub(sub[0])).max(1)
    };
    let layer_count = if sub[3] == 0 || sub[3] == u32::MAX {
        layers.saturating_sub(sub[2]).max(1)
    } else {
        sub[3].min(layers.saturating_sub(sub[2])).max(1)
    };
    let plane_aspect = select_plane_aspect(aspect, sub[4], sub[5]);
    vk::ImageSubresourceRange {
        aspect_mask: plane_aspect,
        base_mip_level: sub[0].min(mips.saturating_sub(1)),
        level_count,
        base_array_layer: sub[2].min(layers.saturating_sub(1)),
        layer_count,
    }
}

fn select_plane_aspect(
    aspect: vk::ImageAspectFlags,
    first_plane: u32,
    num_planes: u32,
) -> vk::ImageAspectFlags {
    let has_ds = aspect.contains(vk::ImageAspectFlags::DEPTH)
        && aspect.contains(vk::ImageAspectFlags::STENCIL);
    if !has_ds || num_planes == 0 || num_planes >= 2 {
        return aspect;
    }
    if first_plane == 0 {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::STENCIL
    }
}

fn decode_subresource(entry: &VkImageEntry, sub: u32) -> (u32, u32, vk::ImageAspectFlags) {
    let mips = entry.mip_levels.max(1);
    let layers = entry.array_layers.max(1);
    let plane = sub / (mips * layers).max(1);
    let rem = sub % (mips * layers).max(1);
    let layer = rem / mips;
    let mip = rem % mips;
    (mip, layer, select_plane_aspect(entry.aspect, plane, 1))
}

fn format_block_info(fmt: DxgiFormat) -> (u32, u32) {
    match fmt {
        DxgiFormat::BC1_TYPELESS
        | DxgiFormat::BC1_UNORM
        | DxgiFormat::BC1_UNORM_SRGB
        | DxgiFormat::BC4_TYPELESS
        | DxgiFormat::BC4_UNORM
        | DxgiFormat::BC4_SNORM => (4, 8),
        DxgiFormat::BC2_TYPELESS
        | DxgiFormat::BC2_UNORM
        | DxgiFormat::BC2_UNORM_SRGB
        | DxgiFormat::BC3_TYPELESS
        | DxgiFormat::BC3_UNORM
        | DxgiFormat::BC3_UNORM_SRGB
        | DxgiFormat::BC5_TYPELESS
        | DxgiFormat::BC5_UNORM
        | DxgiFormat::BC5_SNORM
        | DxgiFormat::BC6H_TYPELESS
        | DxgiFormat::BC6H_UF16
        | DxgiFormat::BC6H_SF16
        | DxgiFormat::BC7_TYPELESS
        | DxgiFormat::BC7_UNORM
        | DxgiFormat::BC7_UNORM_SRGB => (4, 16),
        DxgiFormat::R32G32B32A32_TYPELESS
        | DxgiFormat::R32G32B32A32_FLOAT
        | DxgiFormat::R32G32B32A32_UINT
        | DxgiFormat::R32G32B32A32_SINT => (1, 16),
        DxgiFormat::R32G32B32_TYPELESS
        | DxgiFormat::R32G32B32_FLOAT
        | DxgiFormat::R32G32B32_UINT
        | DxgiFormat::R32G32B32_SINT => (1, 12),
        DxgiFormat::R16G16B16A16_TYPELESS
        | DxgiFormat::R16G16B16A16_FLOAT
        | DxgiFormat::R16G16B16A16_UNORM
        | DxgiFormat::R16G16B16A16_UINT
        | DxgiFormat::R16G16B16A16_SNORM
        | DxgiFormat::R16G16B16A16_SINT
        | DxgiFormat::R32G32_TYPELESS
        | DxgiFormat::R32G32_FLOAT
        | DxgiFormat::R32G32_UINT
        | DxgiFormat::R32G32_SINT => (1, 8),
        DxgiFormat::R8G8_TYPELESS
        | DxgiFormat::R8G8_UNORM
        | DxgiFormat::R8G8_UINT
        | DxgiFormat::R8G8_SNORM
        | DxgiFormat::R8G8_SINT
        | DxgiFormat::R16_TYPELESS
        | DxgiFormat::R16_FLOAT
        | DxgiFormat::D16_UNORM
        | DxgiFormat::R16_UNORM
        | DxgiFormat::R16_UINT
        | DxgiFormat::R16_SNORM
        | DxgiFormat::R16_SINT
        | DxgiFormat::B5G6R5_UNORM
        | DxgiFormat::B5G5R5A1_UNORM
        | DxgiFormat::B4G4R4A4_UNORM => (1, 2),
        DxgiFormat::R8_TYPELESS
        | DxgiFormat::R8_UNORM
        | DxgiFormat::R8_UINT
        | DxgiFormat::R8_SNORM
        | DxgiFormat::R8_SINT
        | DxgiFormat::A8_UNORM => (1, 1),
        _ => (1, 4),
    }
}

fn footprint_copy_params(
    placed: &larp_gpu_abi::PlacedSubresourceFootprint,
    buf_src_box: Option<Box3d>,
    readback: Option<(Option<Box3d>, [u32; 3])>,
) -> (u32, u32, vk::Extent3D, u64) {
    let fp = &placed.footprint;
    let (block_dim, block_bytes) = format_block_info(fp.format);
    let row_blocks = fp.row_pitch / block_bytes.max(1);
    let row_len = row_blocks * block_dim;
    let img_height = fp.height.max(1).next_multiple_of(block_dim);
    let slice_rows = img_height / block_dim;
    let (extent, extra_off) = if let Some((img_box, dst_xyz)) = readback {
        let extent = match img_box {
            Some(b) => vk::Extent3D {
                width: b.right.saturating_sub(b.left).max(1),
                height: b.bottom.saturating_sub(b.top).max(1),
                depth: b.back.saturating_sub(b.front).max(1),
            },
            None => vk::Extent3D {
                width: fp.width.max(1),
                height: fp.height.max(1),
                depth: fp.depth.max(1),
            },
        };
        let bx = dst_xyz[0] / block_dim;
        let by = dst_xyz[1] / block_dim;
        let off = u64::from(dst_xyz[2]) * u64::from(slice_rows) * u64::from(fp.row_pitch)
            + u64::from(by) * u64::from(fp.row_pitch)
            + u64::from(bx) * u64::from(block_bytes);
        (extent, off)
    } else {
        match buf_src_box {
            Some(b) => {
                let w = b.right.saturating_sub(b.left).max(1);
                let h = b.bottom.saturating_sub(b.top).max(1);
                let d = b.back.saturating_sub(b.front).max(1);
                let bx = b.left / block_dim;
                let by = b.top / block_dim;
                let off = u64::from(b.front) * u64::from(slice_rows) * u64::from(fp.row_pitch)
                    + u64::from(by) * u64::from(fp.row_pitch)
                    + u64::from(bx) * u64::from(block_bytes);
                (
                    vk::Extent3D {
                        width: w,
                        height: h,
                        depth: d,
                    },
                    off,
                )
            }
            None => (
                vk::Extent3D {
                    width: fp.width.max(1),
                    height: fp.height.max(1),
                    depth: fp.depth.max(1),
                },
                0,
            ),
        }
    };
    (row_len, img_height, extent, placed.offset + extra_off)
}

fn is_maintenance8_depth_color_compatible(
    src_fmt: vk::Format,
    dst_fmt: vk::Format,
    src_aspect: vk::ImageAspectFlags,
    dst_aspect: vk::ImageAspectFlags,
) -> bool {
    let pair = |ds_fmt: vk::Format,
                color_fmt: vk::Format,
                ds_aspect: vk::ImageAspectFlags,
                color_aspect: vk::ImageAspectFlags|
     -> bool {
        if color_aspect != vk::ImageAspectFlags::COLOR {
            return false;
        }
        match ds_fmt {
            vk::Format::D32_SFLOAT => {
                ds_aspect == vk::ImageAspectFlags::DEPTH
                    && matches!(
                        color_fmt,
                        vk::Format::R32_UINT | vk::Format::R32_SINT | vk::Format::R32_SFLOAT
                    )
            }
            vk::Format::D16_UNORM => {
                ds_aspect == vk::ImageAspectFlags::DEPTH
                    && matches!(
                        color_fmt,
                        vk::Format::R16_UINT
                            | vk::Format::R16_SINT
                            | vk::Format::R16_UNORM
                            | vk::Format::R16_SFLOAT
                    )
            }
            vk::Format::S8_UINT => {
                ds_aspect == vk::ImageAspectFlags::STENCIL
                    && matches!(
                        color_fmt,
                        vk::Format::R8_UINT | vk::Format::R8_SINT | vk::Format::R8_UNORM
                    )
            }
            vk::Format::D32_SFLOAT_S8_UINT => {
                if ds_aspect == vk::ImageAspectFlags::DEPTH {
                    matches!(
                        color_fmt,
                        vk::Format::R32_UINT | vk::Format::R32_SINT | vk::Format::R32_SFLOAT
                    )
                } else if ds_aspect == vk::ImageAspectFlags::STENCIL {
                    matches!(
                        color_fmt,
                        vk::Format::R8_UINT | vk::Format::R8_SINT | vk::Format::R8_UNORM
                    )
                } else {
                    false
                }
            }
            _ => false,
        }
    };
    pair(src_fmt, dst_fmt, src_aspect, dst_aspect)
        || pair(dst_fmt, src_fmt, dst_aspect, src_aspect)
}

fn depth_color_copy_bpp(
    src_fmt: vk::Format,
    dst_fmt: vk::Format,
    src_aspect: vk::ImageAspectFlags,
    dst_aspect: vk::ImageAspectFlags,
) -> u64 {
    if src_aspect == vk::ImageAspectFlags::STENCIL || dst_aspect == vk::ImageAspectFlags::STENCIL {
        return 1;
    }
    let is_16 = |f| {
        matches!(
            f,
            vk::Format::D16_UNORM
                | vk::Format::R16_UNORM
                | vk::Format::R16_UINT
                | vk::Format::R16_SFLOAT
                | vk::Format::R16_SINT
                | vk::Format::R16_SNORM
        )
    };
    if is_16(src_fmt) || is_16(dst_fmt) {
        2
    } else {
        4
    }
}

fn should_enable_primitive_restart(slot: &CmdListSlot, strip_cut: IndexStripCut) -> bool {
    let ib_fmt = slot.index_buffer.map_or(DxgiFormat::UNKNOWN, |ib| ib.format);
    is_strip_topology(slot.topology)
        && matches!(
            (strip_cut, ib_fmt),
            (IndexStripCut::Ffff, DxgiFormat::R16_UINT)
                | (IndexStripCut::Ffffffff, DxgiFormat::R32_UINT)
        )
}

fn clear_color_for_format(fmt: vk::Format, rgba: [f32; 4]) -> vk::ClearColorValue {
    match fmt {
        vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32_UINT
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R32G32_UINT
        | vk::Format::A2B10G10R10_UINT_PACK32
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R16G16_UINT
        | vk::Format::R32_UINT
        | vk::Format::R8G8_UINT
        | vk::Format::R16_UINT
        | vk::Format::R8_UINT => vk::ClearColorValue {
            uint32: [
                rgba[0] as u32,
                rgba[1] as u32,
                rgba[2] as u32,
                rgba[3] as u32,
            ],
        },
        vk::Format::R32G32B32A32_SINT
        | vk::Format::R32G32B32_SINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32G32_SINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::R16G16_SINT
        | vk::Format::R32_SINT
        | vk::Format::R8G8_SINT
        | vk::Format::R16_SINT
        | vk::Format::R8_SINT => vk::ClearColorValue {
            int32: [
                rgba[0] as i32,
                rgba[1] as i32,
                rgba[2] as i32,
                rgba[3] as i32,
            ],
        },
        _ => vk::ClearColorValue { float32: rgba },
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use larp_gpu_abi::{BarrierAccess, BarrierSync, ResourceState};

    use super::{legacy_state_to_vk, map_access, map_sync, mask_for_queue};

    #[test]
    fn indirect_argument_barriers_cover_draw_indirect_and_compute() {
        let sync = map_sync(BarrierSync::EXECUTE_INDIRECT.0, true, true);
        assert!(sync.contains(vk::PipelineStageFlags2::DRAW_INDIRECT));
        assert!(sync.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));

        let access = map_access(
            BarrierAccess::INDIRECT_ARGUMENT.0,
            BarrierSync::EXECUTE_INDIRECT.0,
            true,
        );
        assert!(access.contains(vk::AccessFlags2::INDIRECT_COMMAND_READ));
        assert!(access.contains(vk::AccessFlags2::SHADER_READ));

        let (leg_stage, leg_access, _) =
            legacy_state_to_vk(ResourceState::INDIRECT_ARGUMENT.0, false, true, true);
        assert!(leg_stage.contains(vk::PipelineStageFlags2::DRAW_INDIRECT));
        assert!(leg_stage.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert!(leg_access.contains(vk::AccessFlags2::INDIRECT_COMMAND_READ));
        assert!(leg_access.contains(vk::AccessFlags2::SHADER_READ));
    }

    #[test]
    fn mask_for_queue_strips_non_transfer_stages_on_copy_queue() {
        let forbidden = vk::PipelineStageFlags2::ALL_GRAPHICS
            | vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::DRAW_INDIRECT
            | vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::FRAGMENT_SHADER
            | vk::PipelineStageFlags2::RESOLVE
            | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
        let forbidden_access = vk::AccessFlags2::SHADER_READ
            | vk::AccessFlags2::SHADER_WRITE
            | vk::AccessFlags2::INDIRECT_COMMAND_READ
            | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;

        let (s, a) = mask_for_queue(forbidden, forbidden_access, true);
        assert_eq!(s, vk::PipelineStageFlags2::TRANSFER);
        assert_eq!(a, vk::AccessFlags2::NONE);

        let (s2, a2) = mask_for_queue(
            forbidden | vk::PipelineStageFlags2::COPY,
            forbidden_access | vk::AccessFlags2::TRANSFER_WRITE,
            true,
        );
        assert_eq!(s2, vk::PipelineStageFlags2::COPY);
        assert_eq!(a2, vk::AccessFlags2::TRANSFER_WRITE);

        let (s3, a3) = mask_for_queue(
            vk::PipelineStageFlags2::NONE,
            vk::AccessFlags2::TRANSFER_WRITE,
            true,
        );
        assert_eq!(s3, vk::PipelineStageFlags2::NONE);
        assert_eq!(a3, vk::AccessFlags2::NONE);

        let (s4, a4) = mask_for_queue(forbidden, forbidden_access, false);
        assert_eq!(s4, forbidden);
        assert_eq!(a4, forbidden_access);
    }
}

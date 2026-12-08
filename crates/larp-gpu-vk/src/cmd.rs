use std::collections::VecDeque;
use std::ffi::CString;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk::{self, Handle as _};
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

use super::descriptors::{DescriptorManager, SamplerSetBind, Set0Bind};
use super::device::VkDevice;
use super::handles::HandleTable;
use super::pipeline::{DynamicGraphicsState, PipelineBindingInfo, PipelineManager};
use super::prof::{GpuProfiler, StampKind};
use super::resource::{ResourceStore, VkImageEntry, dxgi_to_vk_format, vk_format_aspect};
use super::rt::RtManager;
use super::shaders::InternalShaders;
use super::timing::TimingManager;

mod copies;
mod draws;
mod helpers;
mod indirect;
mod lifecycle;
mod passes;
mod queries;
mod rendering;
mod state;
mod submit;
#[cfg(test)]
mod tests;

use helpers::*;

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

pub(super) fn parse_indirect_direct_env(val: Option<&str>) -> bool {
    !matches!(
        val.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

fn indirect_direct_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_indirect_direct_env(std::env::var("LARP_INDIRECT_DIRECT").ok().as_deref())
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
    bound_set0_gfx: Set0Bind,
    bound_set0_compute: Set0Bind,
    desc_buffers_bound: bool,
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
    last_marker_id: u32,
    recorded_taps: Vec<(usize, u64)>,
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
        self.bound_set0_gfx = Set0Bind::Unbound;
        self.bound_set0_compute = Set0Bind::Unbound;
        // Cleared only together with both bound_set0_* so the flag never outlives stale offsets.
        self.desc_buffers_bound = false;
        self.gfx_push_dirty = true;
        self.compute_push_dirty = true;
        self.vp_dirty = true;
        self.scissor_dirty = true;
        self.dyn_defaults_dirty = true;
    }

    fn invalidate_gfx_after_internal(&mut self) {
        self.bound_gfx = None;
        self.bound_gfx_handle = None;
        self.last_dyn_state = None;
        self.primitive_restart_enabled = None;
        self.bound_set0_gfx = Set0Bind::Unbound;
        self.bound_set0_compute = Set0Bind::Unbound;
        self.desc_buffers_bound = false;
        self.gfx_push_dirty = true;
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
        self.last_marker_id = 0;
        self.recorded_taps.clear();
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
    recorded_taps: Vec<(usize, u64)>,
}

unsafe impl Send for DeferredCmdRetire {}

struct CmdPoolCache {
    free: [Vec<RecycledCmdPool>; 3],
    deferred: VecDeque<DeferredCmdRetire>,
    deferred_pipelines: VecDeque<(FenceHandle, u64, Vec<vk::Pipeline>)>,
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
    unsubmitted_gfx: Mutex<lifecycle::UnsubmittedGfxTracker>,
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

impl Drop for CmdManager {
    fn drop(&mut self) {
        let has_deferred = self
            .pool_cache
            .lock()
            .map(|c| !c.deferred.is_empty() || !c.deferred_pipelines.is_empty())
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
        let (deferred, free_bundles, deferred_pipes) = {
            if let Ok(mut cache) = self.pool_cache.lock() {
                let d: Vec<DeferredCmdRetire> = cache.deferred.drain(..).collect();
                let p: Vec<(FenceHandle, u64, Vec<vk::Pipeline>)> =
                    cache.deferred_pipelines.drain(..).collect();
                let mut f = Vec::new();
                for bucket in &mut cache.free {
                    f.extend(bucket.drain(..));
                }
                (d, f, p)
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            }
        };
        for (_, _, pipes) in deferred_pipes {
            for p in pipes {
                unsafe {
                    self.device.raw.destroy_pipeline(p, None);
                }
            }
        }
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

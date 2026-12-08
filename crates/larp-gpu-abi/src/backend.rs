use core::fmt;

use crate::barrier::{BufferBarrier, GlobalBarrier, LegacyBarrier, SparseBindOp, TextureBarrier};
use crate::desc::{
    Box3d, ClearValue, DescHeapInfo, DescHeapKind, DeviceCapabilities, IndexBufferView, MemoryKind,
    MemoryPool, PlacedSubresourceFootprint, QueryKind, QueueKind, Rect, ResourceDesc,
    StreamedAllocInfo, StreamedStats, TextureCopyLocation, VertexBufferView, VideoMemoryInfo,
    Viewport,
};
use crate::format::DxgiFormat;
use crate::handles::{
    AccelStructHandle, BufferId, CmdListHandle, CmdSigHandle, DescHeapHandle, FenceHandle,
    FrameGenHandle, HeapId, ImageId, PipelineId, QueryPoolHandle, SwapchainHandle, UpscalerHandle,
};
use crate::pipeline::{
    CardComparePassDesc, CardFetchPassDesc, ComputePipelineDesc, GraphicsPipelineDesc,
    ImportedRange, IndirectClampParams, IndirectKind, RetilePassDesc,
};
use crate::rt::{
    AccelStructCopyMode, AccelStructInputs, AccelStructLevel, AccelStructPrebuildInfo,
    RtInstancesPassDesc, RtPostbuildInfoKind, RtTrianglesPassDesc,
};
use crate::view::{
    BufferSrvDesc, BufferUavDesc, CbvDesc, DsvDesc, ImageSrvDesc, ImageUavDesc, RtvDesc,
    SamplerDesc,
};

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum BackendError {
    OutOfMemory(String),
    DeviceLost(String),
    InvalidHandle(&'static str),
    InvalidArgument(String),
    Unsupported(String),
    Driver { code: i64, message: String },
    Other(String),
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfMemory(msg) => write!(f, "out of memory: {msg}"),
            Self::DeviceLost(msg) => write!(f, "device lost: {msg}"),
            Self::InvalidHandle(kind) => write!(f, "invalid handle: {kind}"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported: {msg}"),
            Self::Driver { code, message } => write!(f, "driver error ({code}): {message}"),
            Self::Other(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for BackendError {}

pub const PIPELINE_COMPILE_REQUIRED_CODE: i64 = 1_000_297_000;

impl BackendError {
    pub fn is_compile_required(&self) -> bool {
        matches!(self, Self::Driver { code: PIPELINE_COMPILE_REQUIRED_CODE, .. })
    }
}

pub type BackendResult<T> = Result<T, BackendError>;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PresentStatus {
    Ok,
    Suboptimal,
    OutOfDate,
    Occluded,
}

#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct UpscalerCaps {
    pub dlss: bool,
    pub fsr: bool,
    pub reason: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct UpscalerCreateDesc {
    pub render_width: u32,
    pub render_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub hdr: bool,
    pub depth_inverted: bool,
    pub auto_exposure: bool,
    pub mv_jittered: bool,
    pub preset: u32,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct UpscalerEvalDesc {
    pub color: ImageId,
    pub depth: ImageId,
    pub motion_vectors: ImageId,
    pub output: ImageId,
    pub exposure: Option<ImageId>,
    pub render_size: [u32; 2],
    pub jitter: [f32; 2],
    pub mv_scale: [f32; 2],
    pub reset: bool,
    pub sharpness: f32,
    pub pre_exposure: f32,
}

#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct FrameGenCaps {
    pub dlss_max_generated: u32,
    pub fsr_supported: bool,
    pub reason: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct FrameGenCreateDesc {
    pub width: u32,
    pub height: u32,
    pub color_format: DxgiFormat,
    pub depth_format: DxgiFormat,
    pub mv_format: DxgiFormat,
    pub hdr: bool,
    pub depth_inverted: bool,
    pub max_generated: u32,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FrameGenEvalDesc {
    pub backbuffer: ImageId,
    pub depth: ImageId,
    pub motion_vectors: ImageId,
    pub output: ImageId,
    pub width: u32,
    pub height: u32,
    pub jitter: [f32; 2],
    pub mv_scale: [f32; 2],
    pub camera_pos: [f32; 3],
    pub camera_up: [f32; 3],
    pub camera_right: [f32; 3],
    pub camera_fwd: [f32; 3],
    pub camera_near: f32,
    pub camera_far: f32,
    pub camera_fov: f32,
    pub reset: bool,
    pub frame_index: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum LatencyMarkerKind {
    SimulationStart = 0,
    SimulationEnd = 1,
    SubmitStart = 2,
    SubmitEnd = 3,
    PresentStart = 4,
    PresentEnd = 5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineCacheFlush {
    Complete,
    Partial { flushed_before_epoch: u64 },
    Skipped,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct CopyBufferRegion {
    pub dst_offset: u64,
    pub src_offset: u64,
    pub size: u64,
}

// One element of a batched acceleration-structure build. The backend orders elements that share a
// handle (it splits the device call and inserts a barrier); the caller must keep the dst, src and
// scratch MEMORY of distinct handles disjoint within one call, and must not batch a top-level
// build together with a bottom-level build it references.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AccelStructBuild<'a> {
    pub dst: AccelStructHandle,
    pub src: Option<AccelStructHandle>,
    pub inputs: &'a AccelStructInputs,
    pub flags: u32,
    pub scratch_va: u64,
}

pub trait HostBackend: Send + Sync + 'static {
    fn capabilities(&self) -> DeviceCapabilities;
    fn format_supports_rt_uav(&self, format: DxgiFormat) -> bool;
    fn format_supports_typed_uav_load(&self, format: DxgiFormat) -> bool;
    fn video_memory_info(&self) -> Option<VideoMemoryInfo>;
    fn device_removed_reason(&self) -> Option<String>;
    fn set_buffer_debug_name(&self, buffer: BufferId, name: &str);
    fn set_image_debug_name(&self, image: ImageId, name: &str);
    fn set_pipeline_debug_name(&self, pipeline: PipelineId, name: &str);
    fn flush_debug_messages(&self);
    fn wait_idle(&self);
    fn dump_gpu_hang_diagnostics(&self) {}
    fn dump_gpu_hang_diagnostics_for(&self, reason: crate::HangReason) {
        let _ = reason;
        self.dump_gpu_hang_diagnostics();
    }
    fn gpu_busy_percent_and_reset(&self) -> Option<f32> {
        None
    }

    fn create_heap(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        allow_textures: bool,
    ) -> BackendResult<HeapId>;
    fn destroy_heap(&self, heap: HeapId);
    fn create_buffer(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        uav: bool,
        accel_struct: bool,
    ) -> BackendResult<BufferId>;
    fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        size: u64,
        uav: bool,
    ) -> BackendResult<BufferId>;
    fn create_reserved_buffer(&self, size: u64, initial_state: u32) -> BackendResult<BufferId>;
    fn destroy_buffer(&self, buffer: BufferId);
    fn buffer_gpu_address(&self, buffer: BufferId) -> u64;
    fn buffer_mapped_ptr(&self, buffer: BufferId) -> Option<*mut u8>;
    fn buffer_desc(&self, buffer: BufferId) -> ResourceDesc;
    fn import_host_memory(&self, _ptr: *mut u8, _len: u64) -> BackendResult<ImportedRange> {
        Err(BackendError::Unsupported("host memory import".into()))
    }
    fn release_import(&self, _buffer: BufferId) {}
    fn queue_bind_sparse(
        &self,
        queue: QueueKind,
        ops: &[SparseBindOp],
        wait_fence: Option<(FenceHandle, u64)>,
        signal_fence: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()>;

    fn create_image(
        &self,
        pool: MemoryPool,
        desc: &ResourceDesc,
        initial_layout: u32,
        castable_formats: &[DxgiFormat],
        clear_value: Option<ClearValue>,
    ) -> BackendResult<ImageId>;
    fn create_placed_image(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &ResourceDesc,
        initial_layout: u32,
        castable_formats: &[DxgiFormat],
        clear_value: Option<ClearValue>,
    ) -> BackendResult<ImageId>;
    fn alloc_streamed_image(
        &self,
        desc: &ResourceDesc,
        initial_state: u32,
        may_grow: bool,
    ) -> BackendResult<(ImageId, StreamedAllocInfo)>;
    fn streamed_allocator_stats(&self) -> Option<StreamedStats>;
    fn destroy_image(&self, image: ImageId);
    fn image_desc(&self, image: ImageId) -> ResourceDesc;
    fn resource_allocation_info(&self, desc: &ResourceDesc) -> (u64, u64);
    fn copyable_footprints(
        &self,
        desc: &ResourceDesc,
        first_sub: u32,
        num_subs: u32,
        base_offset: u64,
        out: &mut [PlacedSubresourceFootprint],
    ) -> u64;

    fn create_descriptor_heap(
        &self,
        kind: DescHeapKind,
        count: u32,
    ) -> BackendResult<(DescHeapHandle, DescHeapInfo)>;
    fn destroy_descriptor_heap(&self, heap: DescHeapHandle);
    fn write_cbv(&self, heap: DescHeapHandle, slot: u32, desc: &CbvDesc);
    fn write_srv_buffer(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferSrvDesc,
    );
    fn write_srv_image(&self, heap: DescHeapHandle, slot: u32, image: ImageId, desc: &ImageSrvDesc);
    fn write_srv_accel_struct(&self, heap: DescHeapHandle, slot: u32, tlas_gpu_va: u64);
    fn write_uav_buffer(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferUavDesc,
    );
    fn write_uav_image(&self, heap: DescHeapHandle, slot: u32, image: ImageId, desc: &ImageUavDesc);
    fn write_null_srv(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat);
    fn write_null_uav(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat);
    fn write_sampler(&self, heap: DescHeapHandle, slot: u32, desc: &SamplerDesc);
    fn copy_descriptors_simple(
        &self,
        dst_heap: DescHeapHandle,
        dst_slot: u32,
        src_heap: DescHeapHandle,
        src_slot: u32,
        count: u32,
    );
    fn advance_descriptor_frame(&self) {}
    fn descriptor_frame_count(&self) -> u32 {
        1
    }
    fn descriptor_frame_stats(&self) -> (u64, u64, u64, u64) {
        (0, 0, 0, 0)
    }

    fn create_graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> BackendResult<PipelineId>;
    fn warm_graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> BackendResult<()> {
        let id = self.create_graphics_pipeline(desc)?;
        self.destroy_pipeline(id);
        Ok(())
    }
    fn warm_graphics_pipeline_pinned(
        &self,
        desc: &GraphicsPipelineDesc,
        _pin: bool,
    ) -> BackendResult<()> {
        self.warm_graphics_pipeline(desc)
    }
    fn trim_pipeline_libraries(&self) -> (usize, usize) {
        (0, 0)
    }
    fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> BackendResult<PipelineId>;
    fn destroy_pipeline(&self, pipeline: PipelineId);
    fn pipeline_cache_set_dir(&self, dir: &std::path::Path);
    fn pipeline_cache_flush(&self);
    fn pipeline_cache_flush_final(&self) -> PipelineCacheFlush {
        self.pipeline_cache_flush();
        PipelineCacheFlush::Complete
    }
    fn pipeline_cache_flush_opportunistic(&self) -> PipelineCacheFlush {
        self.pipeline_cache_flush();
        PipelineCacheFlush::Complete
    }
    fn pipeline_cache_epoch(&self) -> u64 {
        0
    }
    fn pipeline_cache_uuid_hex(&self) -> Option<String> {
        None
    }
    fn set_compile_scope(&self, _scope: crate::pipeline::CompileScope) -> crate::pipeline::CompileScope {
        crate::pipeline::CompileScope::Default
    }
    // Per-thread driver-cache probe; None when the backend cannot answer without compiling.
    fn set_compile_probe(&self, _on: bool) -> Option<bool> {
        None
    }
    fn create_command_signature(
        &self,
        kind: IndirectKind,
        byte_stride: u32,
    ) -> BackendResult<CmdSigHandle>;
    fn destroy_command_signature(&self, sig: CmdSigHandle);

    fn create_cmd_list(
        &self,
        queue: QueueKind,
        initially_open: bool,
    ) -> BackendResult<CmdListHandle>;
    fn open_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()>;
    fn close_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()>;
    fn destroy_cmd_list(&self, cmd: CmdListHandle);
    fn create_fence(&self, initial_value: u64) -> BackendResult<FenceHandle>;
    fn destroy_fence(&self, fence: FenceHandle);
    fn fence_completed_value(&self, fence: FenceHandle) -> u64;
    fn fence_wait_cpu(
        &self,
        fence: FenceHandle,
        value: u64,
        timeout_ns: u64,
    ) -> BackendResult<bool>;
    fn queue_submit(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
    ) -> BackendResult<()>;
    fn queue_signal(&self, queue: QueueKind, fence: FenceHandle, value: u64) -> BackendResult<()>;
    fn queue_wait(&self, queue: QueueKind, fence: FenceHandle, value: u64) -> BackendResult<()>;
    fn queue_clock(&self, queue: QueueKind) -> Option<(u64, u64)>;

    fn cmd_barrier(
        &self,
        cmd: CmdListHandle,
        globals: &[GlobalBarrier],
        textures: &[TextureBarrier],
        buffers: &[BufferBarrier],
    );
    fn cmd_legacy_barriers(&self, cmd: CmdListHandle, barriers: &[LegacyBarrier]);
    fn cmd_set_render_targets(
        &self,
        cmd: CmdListHandle,
        color: &[(ImageId, RtvDesc)],
        depth: Option<(ImageId, DsvDesc)>,
    );
    fn cmd_clear_rtv(
        &self,
        cmd: CmdListHandle,
        image: ImageId,
        desc: &RtvDesc,
        rgba: [f32; 4],
        rects: &[Rect],
    );
    fn cmd_clear_dsv(
        &self,
        cmd: CmdListHandle,
        image: ImageId,
        desc: &DsvDesc,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: &[Rect],
    );
    fn cmd_set_viewports(&self, cmd: CmdListHandle, viewports: &[Viewport]);
    fn cmd_set_scissors(&self, cmd: CmdListHandle, rects: &[Rect]);
    fn cmd_set_blend_factor(&self, cmd: CmdListHandle, factor: [f32; 4]);
    fn cmd_set_stencil_ref(&self, cmd: CmdListHandle, reference: u32);
    fn cmd_set_depth_bounds(&self, cmd: CmdListHandle, min: f32, max: f32);
    fn cmd_set_primitive_topology(&self, cmd: CmdListHandle, topology: u32);

    fn cmd_set_pipeline(&self, cmd: CmdListHandle, pipeline: PipelineId);
    fn cmd_set_descriptor_heaps(
        &self,
        cmd: CmdListHandle,
        view_heap: Option<DescHeapHandle>,
        sampler_heap: Option<DescHeapHandle>,
    );
    fn cmd_set_root_constants(
        &self,
        cmd: CmdListHandle,
        compute: bool,
        param_idx: u32,
        values: &[u32],
        dest_offset: u32,
    );
    fn cmd_set_root_cbv(&self, cmd: CmdListHandle, compute: bool, param_idx: u32, gpu_va: u64);
    fn cmd_set_root_srv(&self, cmd: CmdListHandle, compute: bool, param_idx: u32, gpu_va: u64);
    fn cmd_set_root_uav(&self, cmd: CmdListHandle, compute: bool, param_idx: u32, gpu_va: u64);
    fn cmd_set_root_table(
        &self,
        cmd: CmdListHandle,
        compute: bool,
        param_idx: u32,
        heap: DescHeapHandle,
        slot: u32,
    );
    #[allow(clippy::too_many_arguments)]
    fn cmd_bind_draw_state(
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
        if let Some(p) = pipeline {
            self.cmd_set_pipeline(cmd, p);
        }
        self.cmd_set_root_cbv(cmd, compute, 0, globals_bda);
        self.cmd_set_root_cbv(cmd, compute, 1, root1_bda);
        if let Some(r2) = root2_bda {
            self.cmd_set_root_cbv(cmd, compute, 2, r2);
        }
        if let Some(u0) = ud0 {
            self.cmd_set_root_constants(cmd, compute, 0, u0, 0);
        }
        if let Some(u1) = ud1 {
            self.cmd_set_root_constants(cmd, compute, 1, u1, 0);
        }
    }
    fn cmd_set_vertex_buffers(
        &self,
        cmd: CmdListHandle,
        start_slot: u32,
        views: &[VertexBufferView],
    );
    fn cmd_set_index_buffer(&self, cmd: CmdListHandle, view: Option<IndexBufferView>);
    fn cmd_draw_instanced(
        &self,
        cmd: CmdListHandle,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    );
    fn cmd_draw_indexed_instanced(
        &self,
        cmd: CmdListHandle,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    );
    fn cmd_dispatch(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32);
    fn cmd_dispatch_mesh(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32);
    fn cmd_execute_indirect(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    );
    fn cmd_execute_indirect_direct(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) {
        self.cmd_execute_indirect(cmd, sig, max_count, arg_buf, arg_offset, count_buf);
    }

    fn cmd_copy_buffer_region(
        &self,
        cmd: CmdListHandle,
        dst: BufferId,
        dst_offset: u64,
        src: BufferId,
        src_offset: u64,
        bytes: u64,
    );
    fn cmd_copy_buffer_regions(
        &self,
        cmd: CmdListHandle,
        dst: BufferId,
        src: BufferId,
        regions: &[CopyBufferRegion],
    ) {
        for r in regions {
            self.cmd_copy_buffer_region(cmd, dst, r.dst_offset, src, r.src_offset, r.size);
        }
    }
    fn cmd_copy_image_whole(&self, cmd: CmdListHandle, dst: ImageId, src: ImageId);
    fn cmd_copy_buffer_whole(&self, cmd: CmdListHandle, dst: BufferId, src: BufferId);
    fn cmd_copy_texture_region(
        &self,
        cmd: CmdListHandle,
        dst: &TextureCopyLocation,
        dst_xyz: [u32; 3],
        src: &TextureCopyLocation,
        src_box: Option<Box3d>,
    );
    fn cmd_resolve_subresource(
        &self,
        cmd: CmdListHandle,
        dst: ImageId,
        dst_sub: u32,
        src: ImageId,
        src_sub: u32,
        format: DxgiFormat,
    );
    fn cmd_write_buffer_immediate(
        &self,
        cmd: CmdListHandle,
        buffer: BufferId,
        offset: u64,
        value: u32,
        bottom_of_pipe: bool,
    );
    fn create_query_pool(&self, kind: QueryKind, count: u32) -> BackendResult<QueryPoolHandle>;
    fn destroy_query_pool(&self, pool: QueryPoolHandle);
    fn cmd_begin_query(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        index: u32,
    );
    fn cmd_end_query(&self, cmd: CmdListHandle, pool: QueryPoolHandle, kind: QueryKind, index: u32);
    fn cmd_write_timestamp(&self, cmd: CmdListHandle, pool: QueryPoolHandle, index: u32);
    fn cmd_resolve_query_data(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        start: u32,
        count: u32,
        dst: BufferId,
        dst_offset: u64,
    );
    fn cmd_begin_event(&self, cmd: CmdListHandle, name: &str);
    fn cmd_end_event(&self, cmd: CmdListHandle);
    fn cmd_set_marker(&self, cmd: CmdListHandle, name: &str);

    fn cmd_clamp_indirect(
        &self,
        cmd: CmdListHandle,
        params: &IndirectClampParams,
        src_args_va: u64,
        count_va: u64,
        dst_args_va: u64,
        budget_va: u64,
    );
    fn cmd_card_compare(&self, cmd: CmdListHandle, desc: &CardComparePassDesc);
    fn cmd_card_fetch(&self, cmd: CmdListHandle, desc: &CardFetchPassDesc);
    fn cmd_retile(&self, _cmd: CmdListHandle, _desc: &RetilePassDesc) -> BackendResult<()> {
        Err(BackendError::Unsupported("retile pass".into()))
    }
    fn cmd_draw_depth_plane(
        &self,
        cmd: CmdListHandle,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
    );
    fn cmd_draw_depth_plane_sub(
        &self,
        cmd: CmdListHandle,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
        _first_mip: u32,
        _mip_count: u32,
        _first_slice: u32,
        _slice_count: u32,
    ) {
        self.cmd_draw_depth_plane(cmd, twin, depth, depth_format, sixteen_bit_steps);
    }
    fn cmd_present_plane(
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
    );
    fn cmd_nis_sharpen(
        &self,
        cmd: CmdListHandle,
        src: ImageId,
        dst: ImageId,
        format: DxgiFormat,
        config_words: &[u32; 28],
        width: u32,
        height: u32,
        hdr: bool,
    ) -> BackendResult<()>;
    fn cmd_rt_decode_indices(
        &self,
        cmd: CmdListHandle,
        triangles: u32,
        swap: bool,
        bias: u32,
        src_va: u64,
        dst_va: u64,
    );
    fn cmd_rt_decode_positions(
        &self,
        cmd: CmdListHandle,
        vertices: u32,
        stride: u32,
        header_va: u64,
        src_va: u64,
        dst_va: u64,
    );
    fn cmd_rt_build_instances(&self, cmd: CmdListHandle, params: &RtInstancesPassDesc);
    fn cmd_rt_copy_triangles(&self, cmd: CmdListHandle, params: &RtTrianglesPassDesc);
    fn cmd_rt_copy_pool(
        &self,
        cmd: CmdListHandle,
        dst_offset: u32,
        src_offset: u32,
        dwords: u32,
        pool_va: u64,
    );

    fn rt_prebuild_info(
        &self,
        inputs: &AccelStructInputs,
        flags: u32,
    ) -> BackendResult<AccelStructPrebuildInfo>;
    fn create_accel_struct(
        &self,
        level: AccelStructLevel,
        buffer: BufferId,
        offset: u64,
        size: u64,
    ) -> BackendResult<AccelStructHandle>;
    fn destroy_accel_struct(&self, accel: AccelStructHandle);
    fn accel_struct_gpu_address(&self, accel: AccelStructHandle) -> u64;
    fn cmd_build_accel_struct(
        &self,
        cmd: CmdListHandle,
        dst: AccelStructHandle,
        src: Option<AccelStructHandle>,
        inputs: &AccelStructInputs,
        flags: u32,
        scratch_va: u64,
        postbuild: Option<(BufferId, u64)>,
    );
    fn cmd_copy_accel_struct(
        &self,
        cmd: CmdListHandle,
        dst: AccelStructHandle,
        src: AccelStructHandle,
        mode: AccelStructCopyMode,
    );
    fn cmd_emit_accel_struct_postbuild_info(
        &self,
        cmd: CmdListHandle,
        accel: AccelStructHandle,
        kind: RtPostbuildInfoKind,
        dst: BufferId,
        dst_offset: u64,
    );
    // Records `builds` with one device build call per handle-independent run (credit: lobomfz/PengVIn #1322, dawgs0n).
    fn cmd_build_accel_structs(&self, cmd: CmdListHandle, builds: &[AccelStructBuild<'_>]);
    // Writes the compacted size of `accels[i]` as a little-endian u64 at `dst_offset + 8 * i`, with one
    // barrier before and one after, and one query reset, property write and result copy per contiguous
    // run of valid entries (split further only at the query ring end). Slots whose structure is unknown,
    // unbuilt or not built with ALLOW_COMPACTION are left untouched.
    fn cmd_write_accel_struct_compacted_sizes(
        &self,
        cmd: CmdListHandle,
        accels: &[AccelStructHandle],
        dst: BufferId,
        dst_offset: u64,
    );

    fn hdr_display_info(&self) -> Option<[f32; 3]>;
    fn create_swapchain(
        &self,
        width: u32,
        height: u32,
        format: DxgiFormat,
        hdr10: bool,
    ) -> BackendResult<SwapchainHandle>;
    fn resize_swapchain(
        &self,
        swapchain: SwapchainHandle,
        width: u32,
        height: u32,
        format: DxgiFormat,
        hdr10: bool,
    ) -> BackendResult<()>;
    fn destroy_swapchain(&self, swapchain: SwapchainHandle);
    fn swapchain_acquire_next(&self, swapchain: SwapchainHandle) -> BackendResult<(u32, ImageId)>;
    fn swapchain_present(
        &self,
        swapchain: SwapchainHandle,
        image_index: u32,
        tearing: bool,
        frame_id: u64,
    ) -> BackendResult<PresentStatus>;
    fn swapchain_client_size(&self, swapchain: SwapchainHandle) -> Option<[u32; 2]>;
    fn swapchain_dpi(&self, swapchain: SwapchainHandle) -> Option<(u32, u32)>;
    fn swapchain_toggle_fullscreen(&self, swapchain: SwapchainHandle);

    fn upscaler_prepare(&self) -> UpscalerCaps;
    fn upscaler_create(
        &self,
        cmd: CmdListHandle,
        desc: &UpscalerCreateDesc,
    ) -> BackendResult<UpscalerHandle>;
    fn upscaler_evaluate(
        &self,
        cmd: CmdListHandle,
        handle: UpscalerHandle,
        eval: &UpscalerEvalDesc,
    ) -> BackendResult<()>;
    fn upscaler_destroy(&self, handle: UpscalerHandle);
    fn framegen_caps(&self) -> FrameGenCaps;
    fn framegen_create(
        &self,
        cmd: CmdListHandle,
        desc: &FrameGenCreateDesc,
    ) -> BackendResult<FrameGenHandle>;
    fn framegen_evaluate(
        &self,
        cmd: CmdListHandle,
        handle: FrameGenHandle,
        eval: &FrameGenEvalDesc,
    ) -> BackendResult<()>;
    fn framegen_destroy(&self, handle: FrameGenHandle);
    fn reflex_set_sleep_mode(
        &self,
        swapchain: Option<SwapchainHandle>,
        low_latency: bool,
        boost: bool,
        min_interval_us: u32,
    ) -> bool;
    fn reflex_sleep(&self, swapchain: Option<SwapchainHandle>, frame_id: u64) -> bool;
    fn reflex_set_marker(
        &self,
        swapchain: Option<SwapchainHandle>,
        frame_id: u64,
        kind: LatencyMarkerKind,
    ) -> bool;
}

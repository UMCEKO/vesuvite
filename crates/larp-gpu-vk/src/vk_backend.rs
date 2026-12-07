use std::path::Path;
use std::sync::Arc;

use ash::vk::Handle as _;
use larp_gpu_abi::{
    AccelStructCopyMode, AccelStructHandle, AccelStructInputs, AccelStructLevel,
    AccelStructPrebuildInfo, BackendResult, Box3d, BufferBarrier, BufferId, BufferSrvDesc,
    BufferUavDesc, CardComparePassDesc, CardFetchPassDesc, CbvDesc, ClearValue, CmdListHandle,
    CmdSigHandle, ComputePipelineDesc, CopyBufferRegion, DescHeapHandle, DescHeapInfo,
    DescHeapKind,
    DeviceCapabilities, DsvDesc, DxgiFormat, FenceHandle, FrameGenCaps, FrameGenCreateDesc,
    FrameGenEvalDesc, FrameGenHandle, GlobalBarrier, GraphicsPipelineDesc, HeapId, HostBackend,
    ImageId, ImageSrvDesc, ImageUavDesc, IndexBufferView, IndirectClampParams, IndirectKind,
    LatencyMarkerKind, LegacyBarrier, MemoryKind, MemoryPool, PipelineId,
    PlacedSubresourceFootprint, PresentStatus, QueryKind, QueryPoolHandle, QueueKind, Rect,
    ResourceDesc, RtInstancesPassDesc, RtPostbuildInfoKind, RtTrianglesPassDesc, RtvDesc,
    SamplerDesc, SparseBindOp, StreamedAllocInfo, StreamedStats, SwapchainHandle, TextureBarrier,
    TextureCopyLocation, UpscalerCaps, UpscalerCreateDesc, UpscalerEvalDesc, UpscalerHandle,
    VertexBufferView, VideoMemoryInfo, Viewport,
};

use super::cmd::CmdManager;
use super::descriptors::DescriptorManager;
use super::device::VkDevice;
use super::instance::{VkInstance, WindowSurfaceDesc};
use super::memory::MemoryManager;
use super::pipeline::PipelineManager;
use super::prof::GpuProfiler;
use super::resource::{ResourceStore, dxgi_to_vk_format, is_depth_dxgi};
use super::rt::RtManager;
use super::shaders::InternalShaders;
use super::swapchain::SwapchainManager;
use super::timing::TimingManager;
use super::upscale::{UpscaleManager, query_ngx_required_extensions};

pub struct VulkanBackend {
    device: Arc<VkDevice>,
    memory: Arc<MemoryManager>,
    resources: Arc<ResourceStore>,
    descriptors: Arc<DescriptorManager>,
    pipelines: Arc<PipelineManager>,
    rt: Arc<RtManager>,
    timing: Arc<TimingManager>,
    prof: Arc<GpuProfiler>,
    cmd: Arc<CmdManager>,
    swapchain: Arc<SwapchainManager>,
    upscale: UpscaleManager,
}

impl VulkanBackend {
    pub fn new(surface_desc: WindowSurfaceDesc) -> BackendResult<Self> {
        let (ngx_inst_exts, ngx_dev_exts) = query_ngx_required_extensions();
        let instance = VkInstance::new(&ngx_inst_exts)?;
        let device = VkDevice::new(instance, &ngx_dev_exts)?;
        let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
        let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
        let descriptors = Arc::new(DescriptorManager::new(
            Arc::clone(&device),
            Arc::clone(&resources),
        )?);
        let pipelines = Arc::new(PipelineManager::new(
            Arc::clone(&device),
            Arc::clone(&descriptors),
        )?);
        let shaders = Arc::new(InternalShaders::new(Arc::clone(&device))?);
        let rt = Arc::new(RtManager::new(
            Arc::clone(&device),
            Arc::clone(&resources),
            Arc::clone(&descriptors),
        ));
        let timing = Arc::new(TimingManager::new(Arc::clone(&device)));
        let prof = Arc::new(GpuProfiler::new(Arc::clone(&device)));
        let cmd = Arc::new(CmdManager::new(
            Arc::clone(&device),
            Arc::clone(&resources),
            Arc::clone(&descriptors),
            Arc::clone(&pipelines),
            Arc::clone(&rt),
            shaders,
            Arc::clone(&timing),
            Arc::clone(&prof),
        )?);
        let swapchain = Arc::new(SwapchainManager::new(
            Arc::clone(&device),
            Arc::clone(&resources),
            surface_desc,
        )?);
        let upscale = UpscaleManager::new(
            Arc::clone(&device),
            Arc::clone(&resources),
            Arc::clone(&swapchain),
            Arc::clone(&cmd),
        );
        Ok(Self {
            device,
            memory,
            resources,
            descriptors,
            pipelines,
            rt,
            timing,
            prof,
            cmd,
            swapchain,
            upscale,
        })
    }
}

impl HostBackend for VulkanBackend {
    fn capabilities(&self) -> DeviceCapabilities {
        self.device.caps
    }

    fn format_supports_rt_uav(&self, format: DxgiFormat) -> bool {
        let vk_fmt = dxgi_to_vk_format(format, is_depth_dxgi(format));
        self.device.format_supports_rt_uav(vk_fmt)
    }

    fn format_supports_typed_uav_load(&self, format: DxgiFormat) -> bool {
        let vk_fmt = dxgi_to_vk_format(format, is_depth_dxgi(format));
        self.device.format_supports_typed_uav_load(vk_fmt)
    }

    fn video_memory_info(&self) -> Option<VideoMemoryInfo> {
        self.memory.video_memory_info()
    }

    fn device_removed_reason(&self) -> Option<String> {
        None
    }

    fn set_buffer_debug_name(&self, buffer: BufferId, name: &str) {
        if let Some(entry) = self.resources.get_buffer(buffer) {
            self.device
                .set_debug_name(ash::vk::ObjectType::BUFFER, entry.buffer.as_raw(), name);
        }
    }

    fn set_image_debug_name(&self, image: ImageId, name: &str) {
        if let Some(entry) = self.resources.get_image(image) {
            self.device
                .set_debug_name(ash::vk::ObjectType::IMAGE, entry.image.as_raw(), name);
        }
    }

    fn set_pipeline_debug_name(&self, pipeline: PipelineId, name: &str) {
        self.pipelines.set_pipeline_debug_name(pipeline, name);
    }

    fn flush_debug_messages(&self) {
        self.device.instance.flush_debug_messages();
    }

    fn wait_idle(&self) {
        self.device.wait_idle();
    }

    fn dump_gpu_hang_diagnostics(&self) {
        self.device.dump_gpu_hang_diagnostics();
    }

    fn gpu_busy_percent_and_reset(&self) -> Option<f32> {
        self.device.gpu_busy_percent_and_reset()
    }

    fn create_heap(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        allow_textures: bool,
    ) -> BackendResult<HeapId> {
        self.memory.create_heap(kind, pool, size, allow_textures)
    }

    fn destroy_heap(&self, heap: HeapId) {
        self.memory.destroy_heap(heap);
    }

    fn create_buffer(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        uav: bool,
        accel_struct: bool,
    ) -> BackendResult<BufferId> {
        self.resources
            .create_buffer(kind, pool, size, uav, accel_struct)
    }

    fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        size: u64,
        uav: bool,
    ) -> BackendResult<BufferId> {
        self.resources.create_placed_buffer(heap, offset, size, uav)
    }

    fn create_reserved_buffer(&self, size: u64, initial_state: u32) -> BackendResult<BufferId> {
        self.resources.create_reserved_buffer(size, initial_state)
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        self.resources.destroy_buffer(buffer);
    }

    fn buffer_gpu_address(&self, buffer: BufferId) -> u64 {
        self.resources.buffer_gpu_address(buffer)
    }

    fn buffer_mapped_ptr(&self, buffer: BufferId) -> Option<*mut u8> {
        self.resources.buffer_mapped_ptr(buffer)
    }

    fn buffer_desc(&self, buffer: BufferId) -> ResourceDesc {
        self.resources.buffer_desc(buffer)
    }

    fn queue_bind_sparse(
        &self,
        queue: QueueKind,
        ops: &[SparseBindOp],
        wait_fence: Option<(FenceHandle, u64)>,
        signal_fence: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        self.resources
            .bind_sparse(queue, ops, wait_fence, signal_fence)
    }

    fn create_image(
        &self,
        pool: MemoryPool,
        desc: &ResourceDesc,
        initial_layout: u32,
        castable_formats: &[DxgiFormat],
        clear_value: Option<ClearValue>,
    ) -> BackendResult<ImageId> {
        self.resources
            .create_image(pool, desc, initial_layout, castable_formats, clear_value)
    }

    fn create_placed_image(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &ResourceDesc,
        initial_layout: u32,
        castable_formats: &[DxgiFormat],
        clear_value: Option<ClearValue>,
    ) -> BackendResult<ImageId> {
        self.resources.create_placed_image(
            heap,
            offset,
            desc,
            initial_layout,
            castable_formats,
            clear_value,
        )
    }

    fn alloc_streamed_image(
        &self,
        desc: &ResourceDesc,
        initial_state: u32,
        may_grow: bool,
    ) -> BackendResult<(ImageId, StreamedAllocInfo)> {
        self.resources
            .alloc_streamed_image(desc, initial_state, may_grow)
    }

    fn streamed_allocator_stats(&self) -> Option<StreamedStats> {
        self.memory.streamed_allocator_stats()
    }

    fn destroy_image(&self, image: ImageId) {
        self.resources.destroy_image(image);
    }

    fn image_desc(&self, image: ImageId) -> ResourceDesc {
        self.resources.image_desc(image)
    }

    fn resource_allocation_info(&self, desc: &ResourceDesc) -> (u64, u64) {
        self.resources.resource_allocation_info(desc)
    }

    fn copyable_footprints(
        &self,
        desc: &ResourceDesc,
        first_sub: u32,
        num_subs: u32,
        base_offset: u64,
        out: &mut [PlacedSubresourceFootprint],
    ) -> u64 {
        self.resources
            .copyable_footprints(desc, first_sub, num_subs, base_offset, out)
    }

    fn create_descriptor_heap(
        &self,
        kind: DescHeapKind,
        count: u32,
    ) -> BackendResult<(DescHeapHandle, DescHeapInfo)> {
        self.descriptors.create_descriptor_heap(kind, count)
    }

    fn destroy_descriptor_heap(&self, heap: DescHeapHandle) {
        self.descriptors.destroy_descriptor_heap(heap);
    }

    fn write_cbv(&self, heap: DescHeapHandle, slot: u32, desc: &CbvDesc) {
        self.descriptors.write_cbv(heap, slot, desc);
    }

    fn write_srv_buffer(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferSrvDesc,
    ) {
        self.descriptors.write_srv_buffer(heap, slot, buffer, desc);
    }

    fn write_srv_image(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        image: ImageId,
        desc: &ImageSrvDesc,
    ) {
        self.descriptors.write_srv_image(heap, slot, image, desc);
    }

    fn write_srv_accel_struct(&self, heap: DescHeapHandle, slot: u32, tlas_gpu_va: u64) {
        self.descriptors
            .write_srv_accel_struct(heap, slot, tlas_gpu_va);
    }

    fn write_uav_buffer(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferUavDesc,
    ) {
        self.descriptors.write_uav_buffer(heap, slot, buffer, desc);
    }

    fn write_uav_image(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        image: ImageId,
        desc: &ImageUavDesc,
    ) {
        self.descriptors.write_uav_image(heap, slot, image, desc);
    }

    fn write_null_srv(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat) {
        self.descriptors
            .write_null_srv(heap, slot, dimension, format);
    }

    fn write_null_uav(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat) {
        self.descriptors
            .write_null_uav(heap, slot, dimension, format);
    }

    fn write_sampler(&self, heap: DescHeapHandle, slot: u32, desc: &SamplerDesc) {
        self.descriptors.write_sampler(heap, slot, desc);
    }

    fn copy_descriptors_simple(
        &self,
        dst_heap: DescHeapHandle,
        dst_slot: u32,
        src_heap: DescHeapHandle,
        src_slot: u32,
        count: u32,
    ) {
        self.descriptors
            .copy_descriptors_simple(dst_heap, dst_slot, src_heap, src_slot, count);
    }

    fn advance_descriptor_frame(&self) {
        self.descriptors.advance_frame(&self.device);
        self.prof.on_frame_presented(&self.device, &self.pipelines);
    }

    fn descriptor_frame_count(&self) -> u32 {
        self.descriptors.frame_set_count()
    }

    fn descriptor_frame_stats(&self) -> (u64, u64, u64, u64) {
        self.descriptors.stats()
    }

    fn create_graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> BackendResult<PipelineId> {
        self.pipelines.create_graphics_pipeline(desc)
    }

    fn warm_graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> BackendResult<()> {
        self.pipelines.warm_graphics_pipeline(desc)
    }

    fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> BackendResult<PipelineId> {
        self.pipelines.create_compute_pipeline(desc)
    }

    fn destroy_pipeline(&self, pipeline: PipelineId) {
        self.pipelines.destroy_pipeline(pipeline);
    }

    fn pipeline_cache_set_dir(&self, dir: &Path) {
        self.pipelines.pipeline_cache_set_dir(dir);
    }

    fn pipeline_cache_flush(&self) {
        self.pipelines.pipeline_cache_flush();
    }

    fn pipeline_cache_uuid_hex(&self) -> Option<String> {
        Some(self.pipelines.pipeline_cache_uuid_hex())
    }

    fn create_command_signature(
        &self,
        kind: IndirectKind,
        byte_stride: u32,
    ) -> BackendResult<CmdSigHandle> {
        self.pipelines.create_command_signature(kind, byte_stride)
    }

    fn destroy_command_signature(&self, sig: CmdSigHandle) {
        self.pipelines.destroy_command_signature(sig);
    }

    fn create_cmd_list(
        &self,
        queue: QueueKind,
        initially_open: bool,
    ) -> BackendResult<CmdListHandle> {
        self.cmd.create_cmd_list(queue, initially_open)
    }

    fn open_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
        self.cmd.open_cmd_list(cmd)
    }

    fn close_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
        self.cmd.close_cmd_list(cmd)
    }

    fn destroy_cmd_list(&self, cmd: CmdListHandle) {
        self.cmd.destroy_cmd_list(cmd);
    }

    fn create_fence(&self, initial_value: u64) -> BackendResult<FenceHandle> {
        self.device.create_fence(initial_value)
    }

    fn destroy_fence(&self, fence: FenceHandle) {
        self.device.destroy_fence(fence);
    }

    fn fence_completed_value(&self, fence: FenceHandle) -> u64 {
        self.device.fence_completed_value(fence)
    }

    fn fence_wait_cpu(
        &self,
        fence: FenceHandle,
        value: u64,
        timeout_ns: u64,
    ) -> BackendResult<bool> {
        self.device.fence_wait_cpu(fence, value, timeout_ns)
    }

    fn queue_submit(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
    ) -> BackendResult<()> {
        if queue == QueueKind::Graphics
            && !lists.is_empty()
            && self.swapchain.has_active_acquire()
            && let Some(acq) = self.swapchain.take_graphics_submit_sync()
        {
            let mut wait_buf = Vec::new();
            let waits_slice: &[(FenceHandle, u64)] = if let Some(w) = acq.timeline_wait {
                wait_buf.reserve(waits.len() + 1);
                wait_buf.extend_from_slice(waits);
                wait_buf.push(w);
                wait_buf.as_slice()
            } else {
                waits
            };
            let res = self.cmd.queue_submit_synced(
                queue,
                lists,
                waits_slice,
                signals,
                &acq.bin_waits,
                acq.timeline_signal,
            );
            if res.is_err() {
                self.swapchain.restore_graphics_submit_sync(acq);
            }
            return res;
        }
        self.cmd.queue_submit(queue, lists, waits, signals)
    }

    fn queue_signal(&self, queue: QueueKind, fence: FenceHandle, value: u64) -> BackendResult<()> {
        self.device.queue_signal(queue, fence, value)
    }

    fn queue_wait(&self, queue: QueueKind, fence: FenceHandle, value: u64) -> BackendResult<()> {
        self.device.queue_wait(queue, fence, value)
    }

    fn queue_clock(&self, queue: QueueKind) -> Option<(u64, u64)> {
        self.timing.queue_clock(queue)
    }

    fn cmd_barrier(
        &self,
        cmd: CmdListHandle,
        globals: &[GlobalBarrier],
        textures: &[TextureBarrier],
        buffers: &[BufferBarrier],
    ) {
        self.cmd.cmd_barrier(cmd, globals, textures, buffers);
    }

    fn cmd_legacy_barriers(&self, cmd: CmdListHandle, barriers: &[LegacyBarrier]) {
        self.cmd.cmd_legacy_barriers(cmd, barriers);
    }

    fn cmd_set_render_targets(
        &self,
        cmd: CmdListHandle,
        color: &[(ImageId, RtvDesc)],
        depth: Option<(ImageId, DsvDesc)>,
    ) {
        self.cmd.cmd_set_render_targets(cmd, color, depth);
    }

    fn cmd_clear_rtv(
        &self,
        cmd: CmdListHandle,
        image: ImageId,
        desc: &RtvDesc,
        rgba: [f32; 4],
        rects: &[Rect],
    ) {
        self.cmd.cmd_clear_rtv(cmd, image, desc, rgba, rects);
    }

    fn cmd_clear_dsv(
        &self,
        cmd: CmdListHandle,
        image: ImageId,
        desc: &DsvDesc,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: &[Rect],
    ) {
        self.cmd
            .cmd_clear_dsv(cmd, image, desc, flags, depth, stencil, rects);
    }

    fn cmd_set_viewports(&self, cmd: CmdListHandle, viewports: &[Viewport]) {
        self.cmd.cmd_set_viewports(cmd, viewports);
    }

    fn cmd_set_scissors(&self, cmd: CmdListHandle, rects: &[Rect]) {
        self.cmd.cmd_set_scissors(cmd, rects);
    }

    fn cmd_set_blend_factor(&self, cmd: CmdListHandle, factor: [f32; 4]) {
        self.cmd.cmd_set_blend_factor(cmd, factor);
    }

    fn cmd_set_stencil_ref(&self, cmd: CmdListHandle, reference: u32) {
        self.cmd.cmd_set_stencil_ref(cmd, reference);
    }

    fn cmd_set_depth_bounds(&self, cmd: CmdListHandle, min: f32, max: f32) {
        self.cmd.cmd_set_depth_bounds(cmd, min, max);
    }

    fn cmd_set_primitive_topology(&self, cmd: CmdListHandle, topology: u32) {
        self.cmd.cmd_set_primitive_topology(cmd, topology);
    }

    fn cmd_set_pipeline(&self, cmd: CmdListHandle, pipeline: PipelineId) {
        self.cmd.cmd_set_pipeline(cmd, pipeline);
    }

    fn cmd_set_descriptor_heaps(
        &self,
        cmd: CmdListHandle,
        view_heap: Option<DescHeapHandle>,
        sampler_heap: Option<DescHeapHandle>,
    ) {
        self.cmd
            .cmd_set_descriptor_heaps(cmd, view_heap, sampler_heap);
    }

    fn cmd_set_root_constants(
        &self,
        cmd: CmdListHandle,
        compute: bool,
        param_idx: u32,
        values: &[u32],
        dest_offset: u32,
    ) {
        self.cmd
            .cmd_set_root_constants(cmd, compute, param_idx, values, dest_offset);
    }

    fn cmd_set_root_cbv(&self, cmd: CmdListHandle, compute: bool, param_idx: u32, gpu_va: u64) {
        self.cmd.cmd_set_root_cbv(cmd, compute, param_idx, gpu_va);
    }

    fn cmd_set_root_srv(&self, cmd: CmdListHandle, compute: bool, param_idx: u32, gpu_va: u64) {
        self.cmd.cmd_set_root_srv(cmd, compute, param_idx, gpu_va);
    }

    fn cmd_set_root_uav(&self, cmd: CmdListHandle, compute: bool, param_idx: u32, gpu_va: u64) {
        self.cmd.cmd_set_root_uav(cmd, compute, param_idx, gpu_va);
    }

    fn cmd_set_root_table(
        &self,
        cmd: CmdListHandle,
        compute: bool,
        param_idx: u32,
        heap: DescHeapHandle,
        slot: u32,
    ) {
        self.cmd
            .cmd_set_root_table(cmd, compute, param_idx, heap, slot);
    }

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
        self.cmd.cmd_bind_draw_state(
            cmd,
            compute,
            pipeline,
            globals_bda,
            root1_bda,
            root2_bda,
            ud0,
            ud1,
        );
    }

    fn cmd_set_vertex_buffers(
        &self,
        cmd: CmdListHandle,
        start_slot: u32,
        views: &[VertexBufferView],
    ) {
        self.cmd.cmd_set_vertex_buffers(cmd, start_slot, views);
    }

    fn cmd_set_index_buffer(&self, cmd: CmdListHandle, view: Option<IndexBufferView>) {
        self.cmd.cmd_set_index_buffer(cmd, view);
    }

    fn cmd_draw_instanced(
        &self,
        cmd: CmdListHandle,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) {
        self.cmd.cmd_draw_instanced(
            cmd,
            vertex_count,
            instance_count,
            start_vertex,
            start_instance,
        );
    }

    fn cmd_draw_indexed_instanced(
        &self,
        cmd: CmdListHandle,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) {
        self.cmd.cmd_draw_indexed_instanced(
            cmd,
            index_count,
            instance_count,
            start_index,
            base_vertex,
            start_instance,
        );
    }

    fn cmd_dispatch(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) {
        self.cmd.cmd_dispatch(cmd, x, y, z);
    }

    fn cmd_dispatch_mesh(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) {
        self.cmd.cmd_dispatch_mesh(cmd, x, y, z);
    }

    fn cmd_execute_indirect(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) {
        self.cmd
            .cmd_execute_indirect(cmd, sig, max_count, arg_buf, arg_offset, count_buf);
    }

    fn cmd_execute_indirect_direct(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) {
        self.cmd.cmd_execute_indirect_direct(
            cmd,
            sig,
            max_count,
            arg_buf,
            arg_offset,
            count_buf,
        );
    }

    fn cmd_copy_buffer_region(
        &self,
        cmd: CmdListHandle,
        dst: BufferId,
        dst_offset: u64,
        src: BufferId,
        src_offset: u64,
        bytes: u64,
    ) {
        self.cmd
            .cmd_copy_buffer_region(cmd, dst, dst_offset, src, src_offset, bytes);
    }

    fn cmd_copy_buffer_regions(
        &self,
        cmd: CmdListHandle,
        dst: BufferId,
        src: BufferId,
        regions: &[CopyBufferRegion],
    ) {
        self.cmd.cmd_copy_buffer_regions(cmd, dst, src, regions);
    }

    fn cmd_copy_image_whole(&self, cmd: CmdListHandle, dst: ImageId, src: ImageId) {
        self.cmd.cmd_copy_image_whole(cmd, dst, src);
    }

    fn cmd_copy_buffer_whole(&self, cmd: CmdListHandle, dst: BufferId, src: BufferId) {
        self.cmd.cmd_copy_buffer_whole(cmd, dst, src);
    }

    fn cmd_copy_texture_region(
        &self,
        cmd: CmdListHandle,
        dst: &TextureCopyLocation,
        dst_xyz: [u32; 3],
        src: &TextureCopyLocation,
        src_box: Option<Box3d>,
    ) {
        self.cmd
            .cmd_copy_texture_region(cmd, dst, dst_xyz, src, src_box);
    }

    fn cmd_resolve_subresource(
        &self,
        cmd: CmdListHandle,
        dst: ImageId,
        dst_sub: u32,
        src: ImageId,
        src_sub: u32,
        format: DxgiFormat,
    ) {
        self.cmd
            .cmd_resolve_subresource(cmd, dst, dst_sub, src, src_sub, format);
    }

    fn cmd_write_buffer_immediate(
        &self,
        cmd: CmdListHandle,
        buffer: BufferId,
        offset: u64,
        value: u32,
        bottom_of_pipe: bool,
    ) {
        self.cmd
            .cmd_write_buffer_immediate(cmd, buffer, offset, value, bottom_of_pipe);
    }

    fn create_query_pool(&self, kind: QueryKind, count: u32) -> BackendResult<QueryPoolHandle> {
        self.timing.create_query_pool(kind, count)
    }

    fn destroy_query_pool(&self, pool: QueryPoolHandle) {
        self.timing.destroy_query_pool(pool);
    }

    fn cmd_begin_query(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        index: u32,
    ) {
        self.cmd.cmd_begin_query(cmd, pool, kind, index);
    }

    fn cmd_end_query(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        index: u32,
    ) {
        self.cmd.cmd_end_query(cmd, pool, kind, index);
    }

    fn cmd_write_timestamp(&self, cmd: CmdListHandle, pool: QueryPoolHandle, index: u32) {
        self.cmd.cmd_write_timestamp(cmd, pool, index);
    }

    fn cmd_resolve_query_data(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        start: u32,
        count: u32,
        dst: BufferId,
        dst_offset: u64,
    ) {
        self.cmd
            .cmd_resolve_query_data(cmd, pool, kind, start, count, dst, dst_offset);
    }

    fn cmd_begin_event(&self, cmd: CmdListHandle, name: &str) {
        self.cmd.cmd_begin_event(cmd, name);
    }

    fn cmd_end_event(&self, cmd: CmdListHandle) {
        self.cmd.cmd_end_event(cmd);
    }

    fn cmd_set_marker(&self, cmd: CmdListHandle, name: &str) {
        self.cmd.cmd_set_marker(cmd, name);
    }

    fn cmd_clamp_indirect(
        &self,
        cmd: CmdListHandle,
        params: &IndirectClampParams,
        src_args_va: u64,
        count_va: u64,
        dst_args_va: u64,
        budget_va: u64,
    ) {
        self.cmd
            .cmd_clamp_indirect(cmd, params, src_args_va, count_va, dst_args_va, budget_va);
    }

    fn cmd_card_compare(&self, cmd: CmdListHandle, desc: &CardComparePassDesc) {
        self.cmd.cmd_card_compare(cmd, desc);
    }

    fn cmd_card_fetch(&self, cmd: CmdListHandle, desc: &CardFetchPassDesc) {
        self.cmd.cmd_card_fetch(cmd, desc);
    }

    fn cmd_draw_depth_plane(
        &self,
        cmd: CmdListHandle,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
    ) {
        self.cmd
            .cmd_draw_depth_plane(cmd, twin, depth, depth_format, sixteen_bit_steps);
    }

    fn cmd_draw_depth_plane_sub(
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
        self.cmd.cmd_draw_depth_plane_sub(
            cmd,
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
    ) {
        self.cmd.cmd_present_plane(
            cmd,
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
    ) -> BackendResult<()> {
        self.cmd
            .cmd_nis_sharpen(cmd, src, dst, format, config_words, width, height, hdr)
    }

    fn cmd_rt_decode_indices(
        &self,
        cmd: CmdListHandle,
        triangles: u32,
        swap: bool,
        bias: u32,
        src_va: u64,
        dst_va: u64,
    ) {
        self.cmd
            .cmd_rt_decode_indices(cmd, triangles, swap, bias, src_va, dst_va);
    }

    fn cmd_rt_decode_positions(
        &self,
        cmd: CmdListHandle,
        vertices: u32,
        stride: u32,
        header_va: u64,
        src_va: u64,
        dst_va: u64,
    ) {
        self.cmd
            .cmd_rt_decode_positions(cmd, vertices, stride, header_va, src_va, dst_va);
    }

    fn cmd_rt_build_instances(&self, cmd: CmdListHandle, params: &RtInstancesPassDesc) {
        self.cmd.cmd_rt_build_instances(cmd, params);
    }

    fn cmd_rt_copy_triangles(&self, cmd: CmdListHandle, params: &RtTrianglesPassDesc) {
        self.cmd.cmd_rt_copy_triangles(cmd, params);
    }

    fn cmd_rt_copy_pool(
        &self,
        cmd: CmdListHandle,
        dst_offset: u32,
        src_offset: u32,
        dwords: u32,
        pool_va: u64,
    ) {
        self.cmd
            .cmd_rt_copy_pool(cmd, dst_offset, src_offset, dwords, pool_va);
    }

    fn rt_prebuild_info(
        &self,
        inputs: &AccelStructInputs,
        flags: u32,
    ) -> BackendResult<AccelStructPrebuildInfo> {
        self.rt.prebuild_info(inputs, flags)
    }

    fn create_accel_struct(
        &self,
        level: AccelStructLevel,
        buffer: BufferId,
        offset: u64,
        size: u64,
    ) -> BackendResult<AccelStructHandle> {
        self.rt.create_accel_struct(level, buffer, offset, size)
    }

    fn destroy_accel_struct(&self, accel: AccelStructHandle) {
        self.rt.destroy_accel_struct(accel);
    }

    fn accel_struct_gpu_address(&self, accel: AccelStructHandle) -> u64 {
        self.rt.accel_struct_gpu_address(accel)
    }

    fn cmd_build_accel_struct(
        &self,
        cmd: CmdListHandle,
        dst: AccelStructHandle,
        src: Option<AccelStructHandle>,
        inputs: &AccelStructInputs,
        flags: u32,
        scratch_va: u64,
        postbuild: Option<(BufferId, u64)>,
    ) {
        self.cmd
            .cmd_build_accel_struct(cmd, dst, src, inputs, flags, scratch_va, postbuild);
    }

    fn cmd_copy_accel_struct(
        &self,
        cmd: CmdListHandle,
        dst: AccelStructHandle,
        src: AccelStructHandle,
        mode: AccelStructCopyMode,
    ) {
        self.cmd.cmd_copy_accel_struct(cmd, dst, src, mode);
    }

    fn cmd_emit_accel_struct_postbuild_info(
        &self,
        cmd: CmdListHandle,
        accel: AccelStructHandle,
        kind: RtPostbuildInfoKind,
        dst: BufferId,
        dst_offset: u64,
    ) {
        self.cmd
            .cmd_emit_accel_struct_postbuild_info(cmd, accel, kind, dst, dst_offset);
    }

    fn hdr_display_info(&self) -> Option<[f32; 3]> {
        self.swapchain.hdr_display_info()
    }

    fn create_swapchain(
        &self,
        width: u32,
        height: u32,
        format: DxgiFormat,
        hdr10: bool,
    ) -> BackendResult<SwapchainHandle> {
        self.swapchain
            .create_swapchain(width, height, format, hdr10)
    }

    fn resize_swapchain(
        &self,
        swapchain: SwapchainHandle,
        width: u32,
        height: u32,
        format: DxgiFormat,
        hdr10: bool,
    ) -> BackendResult<()> {
        self.swapchain
            .resize_swapchain(swapchain, width, height, format, hdr10)
    }

    fn destroy_swapchain(&self, swapchain: SwapchainHandle) {
        self.swapchain.destroy_swapchain(swapchain);
    }

    fn swapchain_acquire_next(&self, swapchain: SwapchainHandle) -> BackendResult<(u32, ImageId)> {
        self.swapchain.acquire_next(swapchain)
    }

    fn swapchain_present(
        &self,
        swapchain: SwapchainHandle,
        image_index: u32,
        tearing: bool,
        frame_id: u64,
    ) -> BackendResult<PresentStatus> {
        self.swapchain
            .present(swapchain, image_index, tearing, frame_id)
    }

    fn swapchain_client_size(&self, swapchain: SwapchainHandle) -> Option<[u32; 2]> {
        self.swapchain.client_size(swapchain)
    }

    fn swapchain_dpi(&self, swapchain: SwapchainHandle) -> Option<(u32, u32)> {
        self.swapchain.dpi(swapchain)
    }

    fn swapchain_toggle_fullscreen(&self, swapchain: SwapchainHandle) {
        self.swapchain.toggle_fullscreen(swapchain);
    }

    fn upscaler_prepare(&self) -> UpscalerCaps {
        self.upscale.upscaler_prepare()
    }

    fn upscaler_create(
        &self,
        cmd: CmdListHandle,
        desc: &UpscalerCreateDesc,
    ) -> BackendResult<UpscalerHandle> {
        self.upscale.upscaler_create(cmd, desc)
    }

    fn upscaler_evaluate(
        &self,
        cmd: CmdListHandle,
        handle: UpscalerHandle,
        eval: &UpscalerEvalDesc,
    ) -> BackendResult<()> {
        self.upscale.upscaler_evaluate(cmd, handle, eval)
    }

    fn upscaler_destroy(&self, handle: UpscalerHandle) {
        self.upscale.upscaler_destroy(handle);
    }

    fn framegen_caps(&self) -> FrameGenCaps {
        self.upscale.framegen_caps()
    }

    fn framegen_create(
        &self,
        cmd: CmdListHandle,
        desc: &FrameGenCreateDesc,
    ) -> BackendResult<FrameGenHandle> {
        self.upscale.framegen_create(cmd, desc)
    }

    fn framegen_evaluate(
        &self,
        cmd: CmdListHandle,
        handle: FrameGenHandle,
        eval: &FrameGenEvalDesc,
    ) -> BackendResult<()> {
        self.upscale.framegen_evaluate(cmd, handle, eval)
    }

    fn framegen_destroy(&self, handle: FrameGenHandle) {
        self.upscale.framegen_destroy(handle);
    }

    fn reflex_set_sleep_mode(
        &self,
        swapchain: Option<SwapchainHandle>,
        low_latency: bool,
        boost: bool,
        min_interval_us: u32,
    ) -> bool {
        self.upscale
            .reflex_set_sleep_mode(swapchain, low_latency, boost, min_interval_us)
    }

    fn reflex_sleep(&self, swapchain: Option<SwapchainHandle>, frame_id: u64) -> bool {
        self.upscale.reflex_sleep(swapchain, frame_id)
    }

    fn reflex_set_marker(
        &self,
        swapchain: Option<SwapchainHandle>,
        frame_id: u64,
        kind: LatencyMarkerKind,
    ) -> bool {
        self.upscale.reflex_set_marker(swapchain, frame_id, kind)
    }
}

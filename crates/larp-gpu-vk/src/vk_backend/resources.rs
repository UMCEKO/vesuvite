use super::*;
use ash::vk::Handle as _;

impl VulkanBackend {
    pub(super) fn format_supports_rt_uav_impl(&self, format: DxgiFormat) -> bool {
        let vk_fmt = dxgi_to_vk_format(format, is_depth_dxgi(format));
        self.device.format_supports_rt_uav(vk_fmt)
    }

    pub(super) fn format_supports_typed_uav_load_impl(&self, format: DxgiFormat) -> bool {
        let vk_fmt = dxgi_to_vk_format(format, is_depth_dxgi(format));
        self.device.format_supports_typed_uav_load(vk_fmt)
    }

    pub(super) fn set_buffer_debug_name_impl(&self, buffer: BufferId, name: &str) {
        if let Some(entry) = self.resources.get_buffer(buffer) {
            self.device
                .set_debug_name(ash::vk::ObjectType::BUFFER, entry.buffer.as_raw(), name);
        }
    }

    pub(super) fn set_image_debug_name_impl(&self, image: ImageId, name: &str) {
        if let Some(entry) = self.resources.get_image(image) {
            self.device
                .set_debug_name(ash::vk::ObjectType::IMAGE, entry.image.as_raw(), name);
        }
    }

    pub(super) fn create_buffer_impl(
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

    pub(super) fn queue_bind_sparse_impl(
        &self,
        queue: QueueKind,
        ops: &[SparseBindOp],
        wait_fence: Option<(FenceHandle, u64)>,
        signal_fence: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        self.resources
            .bind_sparse(queue, ops, wait_fence, signal_fence)
    }

    pub(super) fn create_image_impl(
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

    pub(super) fn create_placed_image_impl(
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

    pub(super) fn alloc_streamed_image_impl(
        &self,
        desc: &ResourceDesc,
        initial_state: u32,
        may_grow: bool,
    ) -> BackendResult<(ImageId, StreamedAllocInfo)> {
        self.resources
            .alloc_streamed_image(desc, initial_state, may_grow)
    }

    pub(super) fn copyable_footprints_impl(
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

    pub(super) fn write_srv_accel_struct_impl(&self, heap: DescHeapHandle, slot: u32, tlas_gpu_va: u64) {
        self.descriptors
            .write_srv_accel_struct(heap, slot, tlas_gpu_va);
    }

    pub(super) fn write_null_srv_impl(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat) {
        self.descriptors
            .write_null_srv(heap, slot, dimension, format);
    }

    pub(super) fn write_null_uav_impl(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat) {
        self.descriptors
            .write_null_uav(heap, slot, dimension, format);
    }

    pub(super) fn copy_descriptors_simple_impl(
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

    pub(super) fn advance_descriptor_frame_impl(&self) {
        self.descriptors.advance_frame(&self.device);
        self.prof.on_frame_presented(&self.device, &self.pipelines);
    }

    pub(super) fn queue_submit_impl(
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

    pub(super) fn create_swapchain_impl(
        &self,
        width: u32,
        height: u32,
        format: DxgiFormat,
        hdr10: bool,
    ) -> BackendResult<SwapchainHandle> {
        self.swapchain
            .create_swapchain(width, height, format, hdr10)
    }

    pub(super) fn resize_swapchain_impl(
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

    pub(super) fn swapchain_present_impl(
        &self,
        swapchain: SwapchainHandle,
        image_index: u32,
        tearing: bool,
        frame_id: u64,
    ) -> BackendResult<PresentStatus> {
        self.swapchain
            .present(swapchain, image_index, tearing, frame_id)
    }

    pub(super) fn reflex_set_sleep_mode_impl(
        &self,
        swapchain: Option<SwapchainHandle>,
        low_latency: bool,
        boost: bool,
        min_interval_us: u32,
    ) -> bool {
        self.upscale
            .reflex_set_sleep_mode(swapchain, low_latency, boost, min_interval_us)
    }
}

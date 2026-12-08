use super::*;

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
        let _ = device.live_va.set(Arc::downgrade(&resources));
        let _ = device.live_descriptors.set(Arc::downgrade(&descriptors));        let shaders = Arc::new(InternalShaders::new(Arc::clone(&device))?);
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

use super::*;

impl PipelineManager {
    pub fn new(device: Arc<VkDevice>, descriptors: Arc<DescriptorManager>) -> BackendResult<Self> {
        let vk_cache = if use_in_memory_pipeline_cache() {
            let cache_info = vk::PipelineCacheCreateInfo::default();
            let raw = unsafe {
                device
                    .raw
                    .create_pipeline_cache(&cache_info, None)
                    .map_err(|e| vk_err("create pipeline cache", e))?
            };
            Some(Arc::new(OwnedPipelineCache {
                device: Arc::clone(&device),
                raw,
            }))
        } else {
            None
        };
        let cache = Arc::new(RwLock::new(vk_cache));

        Ok(Self {
            device,
            descriptors,
            cache,
            cache_path: Mutex::new(None),
            loaded_cache_bytes: AtomicU64::new(0),
            cache_dirty: AtomicBool::new(false),
            flush_lock: Mutex::new(()),
            flush_seq: AtomicU64::new(1),
            pipelines: HandleTable::new(),
            debug_names: RwLock::new(FxHashMap::default()),
            cmd_sigs: HandleTable::new(),
            compute_libs: SingleFlightCache::new(),
            vi_libs: SingleFlightCache::new(),
            pre_rast_libs: SingleFlightCache::new(),
            frag_libs: SingleFlightCache::new(),
            frag_out_libs: SingleFlightCache::new(),
        })
    }

    pub(super) fn current_cache(&self) -> (Option<Arc<OwnedPipelineCache>>, vk::PipelineCache) {
        let guard = self.cache.read().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some(c) => (Some(Arc::clone(c)), c.raw),
            None => (None, vk::PipelineCache::null()),
        }
    }

    pub fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc,
    ) -> BackendResult<PipelineId> {
        let is_mesh = desc.ms.is_some();
        let (layout, set1, set2) = self.descriptors.create_pipeline_layout(
            &desc.stage0_schema.static_samplers,
            &desc.ps_schema.static_samplers,
        )?;

        let (vk_pipeline, gpl_libs) = if self.device.has_gpl {
            self.create_gpl_graphics_pipeline(desc, layout, is_mesh)?
        } else {
            (self.create_monolithic_graphics_pipeline(desc, layout, is_mesh)?, Vec::new())
        };

        let dyn_state = Some(DynamicGraphicsState::from_desc(
            desc,
            self.device.caps.depth_bounds,
        ));
        let entry = PipelineEntry {
            pipeline: AtomicU64::new(vk_pipeline.as_raw()),
            layout,
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            set1,
            set2,
            is_mesh,
            strip_cut: desc.strip_cut,
            dyn_state,
            owned: None,
            retired: Mutex::new(Vec::new()),
            _gpl_libs: gpl_libs,
        };
        Ok(self.pipelines.insert(make_pipeline_id, entry))
    }

    pub fn warm_graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> BackendResult<()> {
        if self.device.has_gpl {
            let is_mesh = desc.ms.is_some();
            let pre_rast_layout = self
                .descriptors
                .create_pre_rast_pipeline_layout(&desc.stage0_schema.static_samplers)?;
            self.get_or_create_pre_rast_lib(desc, pre_rast_layout, is_mesh)?;
            let frag_layout = self
                .descriptors
                .create_frag_pipeline_layout(&desc.ps_schema.static_samplers)?;
            self.get_or_create_frag_lib(desc, frag_layout)?;
            return Ok(());
        }
        let id = self.create_graphics_pipeline(desc)?;
        self.destroy_pipeline(id);
        Ok(())
    }

    pub fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> BackendResult<PipelineId> {
        let (layout, set1, _) = self
            .descriptors
            .create_pipeline_layout(&desc.schema.static_samplers, &[])?;

        let key = ComputePipelineKey {
            cs_hash: desc.cs.hash,
            cs_subgroup: desc.cs.required_subgroup_size.filter(|&s| s > 0),
            layout_raw: layout.as_raw(),
        };
        let shared = self.compute_libs.get_or_try_init(key, || {
            let (module, wg_x) = create_shader_module_with_wg_x(&self.device, &desc.cs)?;
            let mut req_sg = key.cs_subgroup.map(|s| {
                vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(s)
            });
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            if let Some(sg) = req_sg.as_mut() {
                if wg_x.is_some_and(|lx| lx > 0 && lx % sg.required_subgroup_size == 0) {
                    stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
                }
                stage = stage.push_next(sg);
            }

            let create_info = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)];
            let res = {
                let _slot = acquire_compute_compile_slot();
                let (_cache_guard, cache) = self.current_cache();
                unsafe {
                    self.device
                        .raw
                        .create_compute_pipelines(cache, &create_info, None)
                }
            };
            unsafe {
                self.device.raw.destroy_shader_module(module, None);
            }
            let vk_pipeline = res
                .map_err(|(_, e)| vk_err("create compute pipeline", e))?
                .into_iter()
                .next()
                .ok_or_else(|| BackendError::Other("empty compute pipeline result".into()))?;
            self.cache_dirty.store(true, Ordering::Release);
            Ok(Arc::new(GplLib {
                device: Arc::clone(&self.device),
                pipeline: vk_pipeline,
            }))
        })?;

        let entry = PipelineEntry {
            pipeline: AtomicU64::new(shared.pipeline.as_raw()),
            layout,
            bind_point: vk::PipelineBindPoint::COMPUTE,
            set1,
            set2: None,
            is_mesh: false,
            strip_cut: IndexStripCut::Disabled,
            dyn_state: None,
            owned: Some(shared),
            retired: Mutex::new(Vec::new()),
            _gpl_libs: Vec::new(),
        };
        Ok(self.pipelines.insert(make_pipeline_id, entry))
    }

    pub(super) fn destroy_pipeline_entry(&self, entry: PipelineEntry) {
        let current = vk::Pipeline::from_raw(entry.pipeline.load(Ordering::Acquire));
        unsafe {
            if entry.owned.is_none() && current != vk::Pipeline::null() {
                self.device.raw.destroy_pipeline(current, None);
            }
            for old in entry
                .retired
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .drain(..)
            {
                self.device.raw.destroy_pipeline(old, None);
            }
        }
    }

    pub fn destroy_pipeline(&self, id: PipelineId) {
        let Some(entry) = self.pipelines.remove(id, pipeline_id_parts) else {
            return;
        };
        self.destroy_pipeline_entry(entry);
    }

    pub fn get_pipeline(&self, id: PipelineId) -> Option<PipelineBindingInfo> {
        self.pipelines.with(id, pipeline_id_parts, |entry| {
            let raw = entry.pipeline.load(Ordering::Acquire);
            PipelineBindingInfo {
                pipeline: vk::Pipeline::from_raw(raw),
                layout: entry.layout,
                bind_point: entry.bind_point,
                set1: entry.set1,
                set2: entry.set2,
                is_mesh: entry.is_mesh,
                strip_cut: entry.strip_cut,
                dyn_state: entry.dyn_state,
            }
        })
    }

    pub fn gpl_lib_counts(&self) -> (usize, usize) {
        (self.pre_rast_libs.len(), self.frag_libs.len())
    }

    pub fn pipeline_count(&self) -> usize {
        self.pipelines.len()
    }

    pub fn set_pipeline_debug_name(&self, id: PipelineId, name: &str) {
        if crate::prof::gpu_profile_enabled() {
            self.debug_names
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(id.index(), name.to_string());
        }
        if let Some(info) = self.get_pipeline(id) {
            self.device
                .set_debug_name(vk::ObjectType::PIPELINE, info.pipeline.as_raw(), name);
        }
    }

    pub fn get_pipeline_debug_name(&self, id_index: u32) -> Option<String> {
        self.debug_names
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id_index)
            .cloned()
    }

    pub fn pipeline_cache_uuid_hex(&self) -> String {
        pipeline_cache_key(
            &self.device.instance.pipeline_cache_uuid,
            self.device.has_maintenance8,
        )
    }

    pub fn pipeline_cache_set_dir(&self, dir: &Path) {
        if !use_in_memory_pipeline_cache() {
            return;
        }
        let _ = std::fs::create_dir_all(dir);
        let (path, initial) = load_initial_pipeline_cache(
            dir,
            self.device.instance.vendor_id,
            self.device.instance.device_id,
            &self.device.instance.pipeline_cache_uuid,
            self.device.has_maintenance8,
        );

        let loaded_bytes = initial.as_ref().map_or(0, Vec::len);
        let create_info = match initial.as_deref() {
            Some(data) => vk::PipelineCacheCreateInfo::default().initial_data(data),
            None => vk::PipelineCacheCreateInfo::default(),
        };
        match unsafe { self.device.raw.create_pipeline_cache(&create_info, None) } {
            Ok(new_raw) => {
                let new_cache = Arc::new(OwnedPipelineCache {
                    device: Arc::clone(&self.device),
                    raw: new_raw,
                });
                let old = {
                    let mut guard = self.cache.write().unwrap_or_else(|e| e.into_inner());
                    if let Some(prev) = guard.as_ref() {
                        let _ = unsafe {
                            self.device
                                .raw
                                .merge_pipeline_caches(new_cache.raw, &[prev.raw])
                        };
                    }
                    guard.replace(new_cache)
                };
                drop(old);
                self.loaded_cache_bytes.store(loaded_bytes as u64, Ordering::Relaxed);
                tracing::info!(
                    path = %path.display(),
                    bytes = loaded_bytes,
                    maintenance8 = self.device.has_maintenance8,
                    "Vulkan pipeline cache ready"
                );
            }
            Err(e) => {
                self.loaded_cache_bytes.store(0, Ordering::Relaxed);
                tracing::warn!(
                    path = %path.display(),
                    error = ?e,
                    "failed to create Vulkan pipeline cache from disk"
                );
            }
        }
        *self.cache_path.lock().unwrap_or_else(|e| e.into_inner()) = Some(path);
    }

    pub fn pipeline_cache_flush(&self) {
        let _flush = self.flush_lock.lock().unwrap_or_else(|e| e.into_inner());
        let Some(path) = self
            .cache_path
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        else {
            return;
        };
        let disk_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        if disk_bytes > 0 && !self.cache_dirty.swap(false, Ordering::AcqRel) {
            return;
        }
        let (_cache_guard, cache) = self.current_cache();
        if cache == vk::PipelineCache::null() {
            return;
        }
        let began = Instant::now();
        match unsafe { self.device.raw.get_pipeline_cache_data(cache) } {
            Ok(data) if !data.is_empty() => {
                let get_ms = began.elapsed().as_millis() as u64;
                let floor = self.loaded_cache_bytes.load(Ordering::Relaxed);
                let new_bytes = data.len() as u64;
                if disk_bytes > 0 && floor > 0 && new_bytes == floor {
                    return;
                }
                if should_skip_cache_shrink(floor, disk_bytes, new_bytes) {
                    tracing::info!(
                        path = %path.display(),
                        new_bytes,
                        loaded_bytes = floor,
                        disk_bytes,
                        "preserving larger Vulkan pipeline cache on disk (vkGetPipelineCacheData returned fewer bytes)"
                    );
                    return;
                }
                let seq = self.flush_seq.fetch_add(1, Ordering::Relaxed);
                let base_name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("vk-pipeline-cache.bin");
                let tmp_name = format!("{base_name}.tmp.{}.{seq}", std::process::id());
                let tmp = path.with_file_name(tmp_name);
                if let Err(e) = std::fs::write(&tmp, &data) {
                    self.cache_dirty.store(true, Ordering::Release);
                    tracing::warn!(path = %tmp.display(), error = %e, "failed to write Vulkan pipeline cache");
                    return;
                }
                if let Err(e) = std::fs::rename(&tmp, &path) {
                    let _ = std::fs::remove_file(&tmp);
                    self.cache_dirty.store(true, Ordering::Release);
                    tracing::warn!(path = %path.display(), error = %e, "failed to rename Vulkan pipeline cache");
                } else {
                    self.loaded_cache_bytes.store(new_bytes, Ordering::Relaxed);
                    tracing::info!(
                        path = %path.display(),
                        bytes = data.len(),
                        get_ms,
                        ms = began.elapsed().as_millis() as u64,
                        "flushed Vulkan pipeline cache"
                    );
                }
            }
            Ok(_) => {}
            Err(e) => {
                self.cache_dirty.store(true, Ordering::Release);
                tracing::warn!(error = ?e, "vkGetPipelineCacheData failed");
            }
        }
    }
}

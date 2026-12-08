use super::private_cache::{MergeMode, MergeOutcome};
use super::*;
use larp_gpu_abi::PipelineCacheFlush;
use std::sync::TryLockError;

impl PipelineEntry {
    pub(super) fn binding_info(&self) -> PipelineBindingInfo {
        PipelineBindingInfo {
            pipeline: vk::Pipeline::from_raw(self.pipeline.load(Ordering::Acquire)),
            layout: self.layout,
            bind_point: self.bind_point,
            set1: self.set1,
            set2: self.set2,
            is_mesh: self.is_mesh,
            strip_cut: self.strip_cut,
            dyn_state: self.dyn_state,
        }
    }
}

impl PipelineManager {
    pub fn new(device: Arc<VkDevice>, descriptors: Arc<DescriptorManager>) -> BackendResult<Self> {
        let larp_env = std::env::var("LARP_VK_PIPELINE_CACHE").ok();
        let gl_disk = std::env::var("__GL_SHADER_DISK_CACHE").ok();
        let mesa_cache_disable = std::env::var("MESA_SHADER_CACHE_DISABLE").ok();
        let driver_id = device.instance.driver_id;
        let pipeline_binary = device.pipeline_binary.is_some();
        let in_memory = in_memory_cache_policy(
            larp_env.as_deref(),
            driver_id,
            gl_disk.as_deref(),
            mesa_cache_disable.as_deref(),
        ) && !pipeline_binary;
        tracing::info!(
            in_memory,
            pipeline_binary,
            ?driver_id,
            nvidia_proprietary = device.instance.is_nvidia_proprietary,
            radv = (driver_id == vk::DriverId::MESA_RADV),
            "Vulkan pipeline cache policy"
        );
        let vk_cache = if in_memory {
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
        let private = PrivateCachePool::new(VkCacheOps(Arc::clone(&device)));
        let pipelines = Arc::new(HandleTable::new());
        let stats = Arc::new(PipelineStats::default());
        let retired_lto = Arc::new(lto::RetiredLtoQueue::new());
        let binary_store = Arc::new(OnceLock::new());
        let lto = if device.gpl_lto {
            lto::LtoWorker::start(
                Arc::clone(&device),
                Arc::clone(&binary_store),
                Arc::clone(&pipelines),
                Arc::clone(&stats),
                Arc::clone(&retired_lto),
            )
        } else {
            lto::LtoWorker::disabled()
        };

        Ok(Self {
            device,
            descriptors,
            in_memory_cache: in_memory,
            cache,
            private,
            cache_path: Mutex::new(None),
            cache_load: Arc::new(CacheLoadLatch::new()),
            loaded_cache_bytes: Arc::new(AtomicU64::new(0)),
            cache_dirty: AtomicBool::new(false),
            flush_lock: Mutex::new(()),
            flush_seq: AtomicU64::new(1),
            pipelines,
            stats,
            lto,
            retired_lto,
            smi: smi::SmiCache::new(),
            binary_store,
            debug_names: RwLock::new(FxHashMap::default()),
            cmd_sigs: HandleTable::new(),
            compute_libs: SingleFlightCache::new(),
            vi_libs: SingleFlightCache::new(),
            pre_rast_libs: SingleFlightCache::new(),
            frag_libs: SingleFlightCache::new(),
            frag_out_libs: SingleFlightCache::new(),
        })
    }

    pub(super) fn current_cache(&self) -> (VkCacheLease<'_>, vk::PipelineCache) {
        // Prewarm compiles use a private cache; probes always check the disk-loaded main cache.
        if current_compile_scope() == CompileScope::Prewarm && self.in_memory_cache && !probe_active() {
            let (lease, raw) = self.private.lease_private();
            return (lease, raw.unwrap_or_else(vk::PipelineCache::null));
        }
        self.main_cache()
    }

    pub(super) fn main_cache(&self) -> (VkCacheLease<'_>, vk::PipelineCache) {
        self.cache_load.wait_ready();
        let (lease, raw) = self.private.lease_main(|| {
            let guard = self.cache.read().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().map(|c| (c.raw, Arc::clone(c)))
        });
        (lease, raw.unwrap_or_else(vk::PipelineCache::null))
    }

    fn merge_private(&self, mode: MergeMode) -> MergeOutcome {
        let outcome = self.private.merge_into(
            || {
                let guard = self.cache.read().unwrap_or_else(|e| e.into_inner());
                guard.as_ref().map(|c| (c.raw, Arc::clone(c)))
            },
            mode,
        );
        if matches!(outcome, MergeOutcome::Merged { .. }) {
            self.cache_dirty.store(true, Ordering::Release);
        }
        outcome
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
            self.device.eds3,
        ));
        let lto_eligible = self.device.gpl_lto && all_libs_retain_lto(&gpl_libs);
        let lto = if lto_eligible { LTO_PENDING } else { LTO_INELIGIBLE };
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
            gpl_libs: Mutex::new(if lto_eligible { gpl_libs } else { Vec::new() }),
            lto: AtomicU8::new(lto),
        };
        Ok(self.pipelines.insert(make_pipeline_id, entry))
    }

    pub fn warm_graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> BackendResult<()> {
        self.warm_graphics_pipeline_pinned(desc, false)
    }

    pub fn warm_graphics_pipeline_pinned(
        &self,
        desc: &GraphicsPipelineDesc,
        pin: bool,
    ) -> BackendResult<()> {
        if probe_missed() {
            return Err(vk_err(
                "warm graphics pipeline",
                vk::Result::PIPELINE_COMPILE_REQUIRED,
            ));
        }
        let res = (|| -> BackendResult<()> {
            if self.device.has_gpl {
                let is_mesh = desc.ms.is_some();
                let pre_rast_layout = self
                    .descriptors
                    .create_pre_rast_pipeline_layout(&desc.stage0_schema.static_samplers)?;
                self.get_or_create_pre_rast_lib(desc, pre_rast_layout, is_mesh, pin)?;
                let frag_layout = self
                    .descriptors
                    .create_frag_pipeline_layout(&desc.ps_schema.static_samplers)?;
                self.get_or_create_frag_lib(desc, frag_layout, pin)?;
                return Ok(());
            }
            let id = self.create_graphics_pipeline(desc)?;
            self.destroy_pipeline(id);
            Ok(())
        })();
        if let Err(ref e) = res {
            note_probe_error(e);
        }
        res
    }

    pub fn trim_pipeline_libraries(&self) -> (usize, usize) {
        if !parse_trim_libs_env(std::env::var("LARP_VK_TRIM_LIBS").ok().as_deref()) {
            let remaining = self.vi_libs.len()
                + self.pre_rast_libs.len()
                + self.frag_libs.len()
                + self.frag_out_libs.len();
            tracing::debug!(evicted = 0, remaining, "Vulkan GPL library trim disabled by LARP_VK_TRIM_LIBS=0");
            return (0, remaining);
        }
        let (vi_evicted, vi_remaining) = self.vi_libs.retain_shared_or_pinned();
        let (pre_rast_evicted, pre_rast_remaining) = self.pre_rast_libs.retain_shared_or_pinned();
        let (frag_evicted, frag_remaining) = self.frag_libs.retain_shared_or_pinned();
        let (frag_out_evicted, frag_out_remaining) = self.frag_out_libs.retain_shared_or_pinned();
        let evicted = vi_evicted + pre_rast_evicted + frag_evicted + frag_out_evicted;
        let remaining = vi_remaining + pre_rast_remaining + frag_remaining + frag_out_remaining;
        if after_trim(evicted, trim_glibc_heap) {
            tracing::info!(
                evicted,
                remaining,
                vi_remaining,
                pre_rast_remaining,
                frag_remaining,
                frag_out_remaining,
                "trimmed unpinned Vulkan GPL libraries"
            );
        } else {
            tracing::debug!(remaining, "no unpinned Vulkan GPL libraries to trim");
        }
        (evicted, remaining)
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
            // Binary keys hash real shader code, so SMI identifier-only stages are skipped.
            let smi = if self.device.pipeline_binary.is_some() {
                None
            } else {
                self.smi_compute_lookup(&desc.cs)
            };
            let (module, wg_x) = match smi {
                Some((_, wg_x)) => (vk::ShaderModule::null(), wg_x),
                None => create_shader_module_with_wg_x(&self.device, &desc.cs)?,
            };
            let mut smi_info = smi.as_ref().map(|(id, _)| {
                vk::PipelineShaderStageModuleIdentifierCreateInfoEXT::default()
                    .identifier(&id.bytes[..id.len as usize])
            });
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
            if let Some(info) = smi_info.as_mut() {
                stage = stage.push_next(info);
            }

            let create_info = vk::ComputePipelineCreateInfo::default()
                .flags(self.create_flags())
                .stage(stage)
                .layout(layout);
            let res = self.create_compute_binary("create compute pipeline", &create_info);
            if module != vk::ShaderModule::null() {
                unsafe {
                    self.device.raw.destroy_shader_module(module, None);
                }
            }
            if smi.is_some() {
                match &res {
                    Ok(_) => {
                        self.stats.smi_probe_hits.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(e) if e.is_compile_required() => {
                        self.stats.smi_probe_misses.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(_) => {}
                }
            }
            let vk_pipeline = res?;
            self.mark_dirty();
            Ok(Arc::new(GplLib::new(
                Arc::clone(&self.device),
                vk_pipeline,
                true,
                false,
            )))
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
            gpl_libs: Mutex::new(Vec::new()),
            lto: AtomicU8::new(LTO_INELIGIBLE),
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
        self.pipelines
            .with(id, pipeline_id_parts, PipelineEntry::binding_info)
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
        let mut key = pipeline_cache_key(
            &self.device.instance.pipeline_cache_uuid,
            CacheMode::of(&self.device),
        );
        if self.device.pipeline_binary.is_some() {
            key.push_str("-pbin");
        } else if !self.in_memory_cache {
            key.push_str("-drv");
        }
        key
    }

    pub fn pipeline_cache_set_dir(&self, dir: &Path) {
        if let Some(pb) = self.device.pipeline_binary.as_ref()
            && self.binary_store.get().is_none()
        {
            match PipelineBinaryStore::open(dir, pb) {
                Ok(store) => {
                    if self.binary_store.set(store).is_ok()
                        && let Some(opened) = self.binary_store.get()
                    {
                        tracing::info!(
                            dir = %opened.root().display(),
                            compressed = pb.caps.compressed_data,
                            internal_cache_disabled = pb.internal_cache_disabled,
                            "opened Vulkan pipeline binary store"
                        );
                    }
                }
                Err(e) => {
                    tracing::warn!(
                        dir = %dir.display(),
                        error = %e,
                        "failed to open Vulkan pipeline binary store; compiling without capture"
                    );
                }
            }
        }
        if !self.in_memory_cache {
            return;
        }
        let path = pipeline_cache_path(
            dir,
            &self.device.instance.pipeline_cache_uuid,
            CacheMode::of(&self.device),
        );
        if !self.cache_load.begin_load(&path) {
            return;
        }
        let guard = LoadGuard::new(Arc::clone(&self.cache_load));
        let _ = std::fs::create_dir_all(dir);
        *self.cache_path.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.clone());
        self.cache_load.start(LoadJob {
            device: Arc::clone(&self.device),
            cache: Arc::clone(&self.cache),
            loaded_bytes: Arc::clone(&self.loaded_cache_bytes),
            dir: dir.to_path_buf(),
            path,
            guard,
        });
    }

    pub fn pipeline_cache_flush(&self) {
        let _ = self.flush_with(MergeMode::Final);
    }

    pub fn pipeline_cache_flush_final(&self) -> PipelineCacheFlush {
        self.log_pipeline_stats("flush_final");
        self.flush_with(MergeMode::Final)
    }

    pub fn pipeline_cache_flush_opportunistic(&self) -> PipelineCacheFlush {
        self.flush_with(MergeMode::Opportunistic)
    }

    pub fn pipeline_cache_epoch(&self) -> u64 {
        self.private.current_epoch()
    }

    fn flush_with(&self, mode: MergeMode) -> PipelineCacheFlush {
        if !self.in_memory_cache {
            return PipelineCacheFlush::Complete;
        }
        let _flush = match mode {
            MergeMode::Final => self.flush_lock.lock().unwrap_or_else(|e| e.into_inner()),
            MergeMode::Opportunistic => match self.flush_lock.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(e)) => e.into_inner(),
                Err(TryLockError::WouldBlock) => return PipelineCacheFlush::Skipped,
            },
        };
        self.cache_load.wait_ready();
        let outcome = self.merge_private(mode);
        match outcome {
            MergeOutcome::Busy => return PipelineCacheFlush::Skipped,
            MergeOutcome::Failed => return PipelineCacheFlush::Skipped,
            _ => {}
        }
        let ok_outcome = match outcome {
            MergeOutcome::Merged { flushed_before_epoch } if flushed_before_epoch != u64::MAX => {
                PipelineCacheFlush::Partial { flushed_before_epoch }
            }
            _ => PipelineCacheFlush::Complete,
        };
        let Some(path) = self
            .cache_path
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        else {
            return PipelineCacheFlush::Skipped;
        };
        let disk_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let loaded_bytes = self.loaded_cache_bytes.load(Ordering::Relaxed);
        let was_dirty = self.cache_dirty.load(Ordering::Acquire)
            && self.cache_dirty.swap(false, Ordering::AcqRel);
        if !was_dirty && (disk_bytes > 0 || loaded_bytes == 0) {
            return ok_outcome;
        }
        let (_cache_guard, cache) = self.main_cache();
        if cache == vk::PipelineCache::null() {
            self.cache_dirty.store(true, Ordering::Release);
            return PipelineCacheFlush::Skipped;
        }
        let began = Instant::now();
        match unsafe { self.device.raw.get_pipeline_cache_data(cache) } {
            Ok(data) if !data.is_empty() => {
                let get_ms = began.elapsed().as_millis() as u64;
                let floor = self.loaded_cache_bytes.load(Ordering::Relaxed);
                let new_bytes = data.len() as u64;
                if disk_bytes > 0 && floor > 0 && new_bytes == floor {
                    tracing::debug!(
                        path = %path.display(),
                        bytes = new_bytes,
                        "Vulkan pipeline cache unchanged since last flush; not rewritten"
                    );
                    return ok_outcome;
                }
                if should_skip_cache_shrink(floor, disk_bytes, new_bytes) {
                    tracing::info!(
                        path = %path.display(),
                        new_bytes,
                        loaded_bytes = floor,
                        disk_bytes,
                        "preserving larger Vulkan pipeline cache on disk (vkGetPipelineCacheData returned fewer bytes)"
                    );
                    self.cache_dirty.store(true, Ordering::Release);
                    return PipelineCacheFlush::Skipped;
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
                    return PipelineCacheFlush::Skipped;
                }
                if let Err(e) = std::fs::rename(&tmp, &path) {
                    let _ = std::fs::remove_file(&tmp);
                    self.cache_dirty.store(true, Ordering::Release);
                    tracing::warn!(path = %path.display(), error = %e, "failed to rename Vulkan pipeline cache");
                    return PipelineCacheFlush::Skipped;
                }
                self.loaded_cache_bytes.store(new_bytes, Ordering::Relaxed);
                tracing::info!(
                    path = %path.display(),
                    bytes = data.len(),
                    get_ms,
                    ms = began.elapsed().as_millis() as u64,
                    "flushed Vulkan pipeline cache"
                );
                ok_outcome
            }
            Ok(_) => {
                self.cache_dirty.store(true, Ordering::Release);
                PipelineCacheFlush::Skipped
            }
            Err(e) => {
                self.cache_dirty.store(true, Ordering::Release);
                tracing::warn!(error = ?e, "vkGetPipelineCacheData failed");
                PipelineCacheFlush::Skipped
            }
        }
    }
}

/// Runs `trim_heap` only after an eviction; returns whether the trim is worth an info line.
fn after_trim(evicted: usize, trim_heap: impl FnOnce()) -> bool {
    if evicted == 0 {
        return false;
    }
    trim_heap();
    true
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn trim_glibc_heap() {
    unsafe {
        libc::malloc_trim(0);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn trim_glibc_heap() {}

#[cfg(test)]
mod trim_tests {
    use super::after_trim;
    use std::cell::Cell;

    #[test]
    fn no_eviction_skips_the_heap_trim_and_the_info_line() {
        let trims = Cell::new(0);
        assert!(!after_trim(0, || trims.set(trims.get() + 1)));
        assert_eq!(trims.get(), 0);
    }

    #[test]
    fn an_eviction_trims_the_heap_once_and_logs() {
        let trims = Cell::new(0);
        assert!(after_trim(3, || trims.set(trims.get() + 1)));
        assert_eq!(trims.get(), 1);
    }
}

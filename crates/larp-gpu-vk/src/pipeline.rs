use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::Instant;

use ash::vk;
use ash::vk::Handle as _;
use larp_gpu_abi::{
    BackendError, BackendResult, BlendDesc, CmdSigHandle, ComputePipelineDesc, DepthStencilDesc1,
    DepthStencilOpDesc, DxgiFormat, GraphicsPipelineDesc, IndexStripCut, IndirectKind,
    InputElement, PipelineId, PrimitiveTopologyType, RasterizerDesc, RtFormatArray, ShaderBytecode,
};

use super::descriptors::DescriptorManager;
use super::device::VkDevice;
use super::handles::HandleTable;
use super::resource::{dxgi_to_vk_format, is_depth_dxgi, vk_format_aspect};

#[derive(Default)]
struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().expect("8 bytes"));
            self.add(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().expect("4 bytes"));
            self.add(u64::from(w));
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let w = u16::from_ne_bytes(bytes[..2].try_into().expect("2 bytes"));
            self.add(u64::from(w));
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.add(i as u32 as u64);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.add(i as u64);
    }
}

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

// Reserve PipelineId::index() == 0 as the profiler's "no pipeline bound" sentinel.
#[inline]
fn make_pipeline_id(slot: u32, generation: u32) -> PipelineId {
    let index = slot.checked_add(1).expect("pipeline handle overflow");
    PipelineId::from_parts(index, generation)
}

#[inline]
fn pipeline_id_parts(id: PipelineId) -> (u32, u32) {
    match id.index().checked_sub(1) {
        Some(slot) => (slot, id.generation()),
        None => (u32::MAX, 0),
    }
}

#[inline]
fn cmd_sig_parts(sig: CmdSigHandle) -> (u32, u32) {
    (sig.index(), sig.generation())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicStencilOp {
    pub fail_op: vk::StencilOp,
    pub pass_op: vk::StencilOp,
    pub depth_fail_op: vk::StencilOp,
    pub compare_op: vk::CompareOp,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicGraphicsState {
    pub cull_mode: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    pub depth_bias_enable: bool,
    pub depth_bias_constant: f32,
    pub depth_bias_clamp: f32,
    pub depth_bias_slope: f32,
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: vk::CompareOp,
    pub depth_bounds_test_enable: bool,
    pub stencil_test_enable: bool,
    pub stencil_front: DynamicStencilOp,
    pub stencil_back: DynamicStencilOp,
    pub stencil_compare_mask: u32,
    pub stencil_write_mask: u32,
}

impl Default for DynamicGraphicsState {
    fn default() -> Self {
        let keep = DynamicStencilOp {
            fail_op: vk::StencilOp::KEEP,
            pass_op: vk::StencilOp::KEEP,
            depth_fail_op: vk::StencilOp::KEEP,
            compare_op: vk::CompareOp::ALWAYS,
        };
        Self {
            cull_mode: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::CLOCKWISE,
            depth_bias_enable: false,
            depth_bias_constant: 0.0,
            depth_bias_clamp: 0.0,
            depth_bias_slope: 0.0,
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_op: vk::CompareOp::ALWAYS,
            depth_bounds_test_enable: false,
            stencil_test_enable: false,
            stencil_front: keep,
            stencil_back: keep,
            stencil_compare_mask: 0xFF,
            stencil_write_mask: 0xFF,
        }
    }
}

impl DynamicGraphicsState {
    fn from_desc(desc: &GraphicsPipelineDesc, device_depth_bounds: bool) -> Self {
        let r = &desc.rasterizer;
        let ds = &desc.depth_stencil;
        let base = &ds.base;
        let cull_mode = match r.cull_mode {
            2 => vk::CullModeFlags::FRONT,
            3 => vk::CullModeFlags::BACK,
            _ => vk::CullModeFlags::NONE,
        };
        let front_face = if r.front_counter_clockwise != 0 {
            vk::FrontFace::COUNTER_CLOCKWISE
        } else {
            vk::FrontFace::CLOCKWISE
        };
        let depth_bias_enable = r.depth_bias != 0 || r.slope_scaled_depth_bias != 0.0;
        let map_stencil = |op: &DepthStencilOpDesc| DynamicStencilOp {
            fail_op: d3d12_stencil_op(op.stencil_fail_op),
            pass_op: d3d12_stencil_op(op.stencil_pass_op),
            depth_fail_op: d3d12_stencil_op(op.stencil_depth_fail_op),
            compare_op: d3d12_compare_op(op.stencil_func),
        };
        Self {
            cull_mode,
            front_face,
            depth_bias_enable,
            depth_bias_constant: r.depth_bias as f32,
            depth_bias_clamp: r.depth_bias_clamp,
            depth_bias_slope: r.slope_scaled_depth_bias,
            depth_test_enable: base.depth_enable != 0,
            depth_write_enable: base.depth_write_mask != 0,
            depth_compare_op: d3d12_compare_op(base.depth_func),
            depth_bounds_test_enable: ds.depth_bounds_test_enable != 0 && device_depth_bounds,
            stencil_test_enable: base.stencil_enable != 0,
            stencil_front: map_stencil(&base.front_face),
            stencil_back: map_stencil(&base.back_face),
            stencil_compare_mask: u32::from(base.stencil_read_mask),
            stencil_write_mask: u32::from(base.stencil_write_mask),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PipelineBindingInfo {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub bind_point: vk::PipelineBindPoint,
    pub set1: Option<vk::DescriptorSet>,
    pub set2: Option<vk::DescriptorSet>,
    pub is_mesh: bool,
    pub strip_cut: IndexStripCut,
    pub dyn_state: Option<DynamicGraphicsState>,
}

#[derive(Clone, Copy, Debug)]
pub struct CmdSigInfo {
    pub kind: IndirectKind,
    pub byte_stride: u32,
}

struct PipelineEntry {
    pipeline: AtomicU64,
    layout: vk::PipelineLayout,
    bind_point: vk::PipelineBindPoint,
    set1: Option<vk::DescriptorSet>,
    set2: Option<vk::DescriptorSet>,
    is_mesh: bool,
    strip_cut: IndexStripCut,
    dyn_state: Option<DynamicGraphicsState>,
    owned: Option<Arc<GplLib>>,
    retired: Mutex<Vec<vk::Pipeline>>,
    _gpl_libs: Vec<Arc<GplLib>>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ComputePipelineKey {
    cs_hash: u64,
    cs_subgroup: Option<u32>,
    layout_raw: u64,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct VertexInputKey {
    elements: Vec<(u32, u32, u32, u32, u32)>,
    topology_type: PrimitiveTopologyType,
    strip_cut: IndexStripCut,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct RasterizerKey {
    fill_mode: u32,
    depth_clip_enable: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PreRastKey {
    stage0_hash: u64,
    stage0_subgroup: Option<u32>,
    is_mesh: bool,
    gs_hash: Option<u64>,
    rasterizer: RasterizerKey,
    layout_raw: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct FragShaderKey {
    ps_hash: Option<u64>,
    ps_subgroup: Option<u32>,
    dsv_format: DxgiFormat,
    sample_count: u32,
    sample_mask: u32,
    alpha_to_coverage: bool,
    layout_raw: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct FragOutputKey {
    rt_formats: RtFormatArray,
    dsv_format: DxgiFormat,
    blend: BlendDesc,
    sample_count: u32,
    sample_mask: u32,
}

struct ComputeCompileGuard {
    gate: Arc<(Mutex<usize>, Condvar)>,
}

impl Drop for ComputeCompileGuard {
    fn drop(&mut self) {
        let mut active = self.gate.0.lock().unwrap_or_else(|e| e.into_inner());
        *active = active.saturating_sub(1);
        self.gate.1.notify_one();
    }
}

fn acquire_compute_compile_slot() -> ComputeCompileGuard {
    static GATE: OnceLock<(Arc<(Mutex<usize>, Condvar)>, usize)> = OnceLock::new();
    let (gate, limit) = GATE.get_or_init(|| {
        let cpus = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4);
        let default_limit = (cpus * 3 / 4).clamp(4, 18);
        let limit = std::env::var("LARP_VK_COMPUTE_COMPILE_LIMIT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(default_limit);
        (Arc::new((Mutex::new(0), Condvar::new())), limit)
    });
    let mut active = gate.0.lock().unwrap_or_else(|e| e.into_inner());
    while *active >= *limit {
        active = gate.1.wait(active).unwrap_or_else(|e| e.into_inner());
    }
    *active += 1;
    ComputeCompileGuard { gate: Arc::clone(gate) }
}

fn acquire_gfx_compile_slot() -> ComputeCompileGuard {
    static GATE: OnceLock<(Arc<(Mutex<usize>, Condvar)>, usize)> = OnceLock::new();
    let (gate, limit) = GATE.get_or_init(|| {
        let cpus = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4);
        let default_limit = (cpus * 3 / 4).clamp(4, 18);
        let limit = std::env::var("LARP_VK_GFX_COMPILE_LIMIT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(default_limit);
        (Arc::new((Mutex::new(0), Condvar::new())), limit)
    });
    let mut active = gate.0.lock().unwrap_or_else(|e| e.into_inner());
    while *active >= *limit {
        active = gate.1.wait(active).unwrap_or_else(|e| e.into_inner());
    }
    *active += 1;
    ComputeCompileGuard { gate: Arc::clone(gate) }
}

struct OwnedPipelineCache {
    device: Arc<VkDevice>,
    raw: vk::PipelineCache,
}

impl Drop for OwnedPipelineCache {
    fn drop(&mut self) {
        if self.raw != vk::PipelineCache::null() {
            unsafe {
                self.device.raw.destroy_pipeline_cache(self.raw, None);
            }
        }
    }
}

enum InFlightState<V> {
    Building,
    Ready(V),
    Failed,
}

type InFlightEntry<V> = Arc<(Mutex<InFlightState<V>>, Condvar)>;

struct SingleFlightCache<K, V> {
    ready: RwLock<FxHashMap<K, V>>,
    inflight: Mutex<FxHashMap<K, InFlightEntry<V>>>,
}

impl<K: Eq + std::hash::Hash + Clone, V: Clone> SingleFlightCache<K, V> {
    fn new() -> Self {
        Self {
            ready: RwLock::new(FxHashMap::default()),
            inflight: Mutex::new(FxHashMap::default()),
        }
    }

    fn get_or_try_init<E>(&self, key: K, build: impl FnOnce() -> Result<V, E>) -> Result<V, E> {
        if let Some(v) = self.ready.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return Ok(v.clone());
        }

        let entry = loop {
            let existing = {
                let mut inflight = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(v) = self.ready.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
                    return Ok(v.clone());
                }
                if let Some(e) = inflight.get(&key) {
                    Some(Arc::clone(e))
                } else {
                    let e = Arc::new((Mutex::new(InFlightState::Building), Condvar::new()));
                    inflight.insert(key.clone(), Arc::clone(&e));
                    break e;
                }
            };
            if let Some(waiter) = existing {
                let mut state = waiter.0.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    match &*state {
                        InFlightState::Building => {
                            state = waiter.1.wait(state).unwrap_or_else(|e| e.into_inner());
                        }
                        InFlightState::Ready(v) => return Ok(v.clone()),
                        InFlightState::Failed => break,
                    }
                }
            }
        };

        struct Cleanup<'a, K: Eq + std::hash::Hash, V> {
            cache: &'a SingleFlightCache<K, V>,
            key: Option<K>,
            entry: InFlightEntry<V>,
        }
        impl<K: Eq + std::hash::Hash, V> Drop for Cleanup<'_, K, V> {
            fn drop(&mut self) {
                if let Some(k) = self.key.take() {
                    let mut inflight = self.cache.inflight.lock().unwrap_or_else(|e| e.into_inner());
                    inflight.remove(&k);
                    let mut state = self.entry.0.lock().unwrap_or_else(|e| e.into_inner());
                    *state = InFlightState::Failed;
                    self.entry.1.notify_all();
                }
            }
        }

        let mut cleanup = Cleanup {
            cache: self,
            key: Some(key.clone()),
            entry: Arc::clone(&entry),
        };
        let value = build()?;
        {
            let mut inflight = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
            self.ready
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(key.clone(), value.clone());
            inflight.remove(&key);
            let mut state = entry.0.lock().unwrap_or_else(|e| e.into_inner());
            *state = InFlightState::Ready(value.clone());
            entry.1.notify_all();
        }
        cleanup.key = None;
        Ok(value)
    }

    fn len(&self) -> usize {
        self.ready.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    fn clear(&mut self) {
        self.inflight.get_mut().unwrap().clear();
        self.ready.get_mut().unwrap().clear();
    }
}

struct GplLib {
    device: Arc<VkDevice>,
    pipeline: vk::Pipeline,
}

impl Drop for GplLib {
    fn drop(&mut self) {
        if self.pipeline != vk::Pipeline::null() {
            unsafe {
                self.device.raw.destroy_pipeline(self.pipeline, None);
            }
        }
    }
}

pub struct PipelineManager {
    device: Arc<VkDevice>,
    descriptors: Arc<DescriptorManager>,
    cache: Arc<RwLock<Option<Arc<OwnedPipelineCache>>>>,
    cache_path: Mutex<Option<PathBuf>>,
    loaded_cache_bytes: AtomicU64,
    cache_dirty: AtomicBool,
    flush_lock: Mutex<()>,
    flush_seq: AtomicU64,
    pipelines: HandleTable<PipelineEntry>,
    debug_names: RwLock<FxHashMap<u32, String>>,
    cmd_sigs: HandleTable<CmdSigInfo>,
    compute_libs: SingleFlightCache<ComputePipelineKey, Arc<GplLib>>,
    vi_libs: SingleFlightCache<VertexInputKey, Arc<GplLib>>,
    pre_rast_libs: SingleFlightCache<PreRastKey, Arc<GplLib>>,
    frag_libs: SingleFlightCache<FragShaderKey, Arc<GplLib>>,
    frag_out_libs: SingleFlightCache<FragOutputKey, Arc<GplLib>>,
}

fn use_in_memory_pipeline_cache() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("LARP_VK_PIPELINE_CACHE").as_deref() != Ok("0"))
}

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

    fn current_cache(&self) -> (Option<Arc<OwnedPipelineCache>>, vk::PipelineCache) {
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

    fn destroy_pipeline_entry(&self, entry: PipelineEntry) {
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

    pub fn create_command_signature(
        &self,
        kind: IndirectKind,
        byte_stride: u32,
    ) -> BackendResult<CmdSigHandle> {
        Ok(self.cmd_sigs.insert(
            CmdSigHandle::from_parts,
            CmdSigInfo { kind, byte_stride },
        ))
    }

    pub fn destroy_command_signature(&self, sig: CmdSigHandle) {
        let _ = self.cmd_sigs.remove(sig, cmd_sig_parts);
    }

    pub fn get_command_signature(&self, sig: CmdSigHandle) -> Option<CmdSigInfo> {
        self.cmd_sigs.get(sig, cmd_sig_parts)
    }

    fn create_gpl_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc,
        layout: vk::PipelineLayout,
        is_mesh: bool,
    ) -> BackendResult<(vk::Pipeline, Vec<Arc<GplLib>>)> {
        let pre_rast_layout = self
            .descriptors
            .create_pre_rast_pipeline_layout(&desc.stage0_schema.static_samplers)?;
        let frag_layout = self
            .descriptors
            .create_frag_pipeline_layout(&desc.ps_schema.static_samplers)?;
        let mut libs = Vec::with_capacity(4);
        if !is_mesh {
            libs.push(self.get_or_create_vi_lib(desc)?);
        }
        libs.push(self.get_or_create_pre_rast_lib(desc, pre_rast_layout, is_mesh)?);
        libs.push(self.get_or_create_frag_lib(desc, frag_layout)?);
        libs.push(self.get_or_create_frag_out_lib(desc)?);

        let raw_libs: Vec<vk::Pipeline> = libs.iter().map(|l| l.pipeline).collect();
        let mut lib_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(&raw_libs);
        let create_info = [vk::GraphicsPipelineCreateInfo::default()
            .layout(layout)
            .push_next(&mut lib_info)];
        let (_cache_guard, cache) = self.current_cache();
        let vk_pipeline = unsafe {
            self.device
                .raw
                .create_graphics_pipelines(cache, &create_info, None)
                .map_err(|(_, e)| vk_err("fast-link gpl graphics pipeline", e))?
                .into_iter()
                .next()
                .ok_or_else(|| BackendError::Other("empty gpl pipeline result".into()))?
        };
        self.cache_dirty.store(true, Ordering::Release);
        Ok((vk_pipeline, libs))
    }

    fn get_or_create_vi_lib(&self, desc: &GraphicsPipelineDesc) -> BackendResult<Arc<GplLib>> {
        let key = VertexInputKey {
            elements: desc
                .input_layout
                .iter()
                .map(|e| {
                    (
                        e.format.0,
                        e.input_slot,
                        e.aligned_byte_offset,
                        e.input_slot_class,
                        e.instance_data_step_rate,
                    )
                })
                .collect(),
            topology_type: desc.topology_type,
            strip_cut: desc.strip_cut,
        };
        self.vi_libs.get_or_try_init(key, || {
            let (bindings, attrs, divisors) = build_vertex_input(&desc.input_layout);
            let mut div_info = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
                .vertex_binding_divisors(&divisors);
            let mut vi_state = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&bindings)
                .vertex_attribute_descriptions(&attrs);
            if !divisors.is_empty() && self.device.has_vertex_attr_divisor {
                vi_state = vi_state.push_next(&mut div_info);
            }
            let strip_cut = desc.strip_cut != IndexStripCut::Disabled;
            let (ia_topo, ia_restart) = resolve_ia_topology(desc.topology_type, strip_cut);
            let ia_state = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(ia_topo)
                .primitive_restart_enable(ia_restart);
            let dyn_states = [
                vk::DynamicState::PRIMITIVE_TOPOLOGY,
                vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
                vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
            ];
            let dyn_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
            let create_info = [vk::GraphicsPipelineCreateInfo::default()
                .flags(vk::PipelineCreateFlags::LIBRARY_KHR)
                .vertex_input_state(&vi_state)
                .input_assembly_state(&ia_state)
                .dynamic_state(&dyn_state)
                .push_next(&mut gpl_info)];

            let (_cache_guard, cache) = self.current_cache();
            let created = unsafe {
                self.device
                    .raw
                    .create_graphics_pipelines(cache, &create_info, None)
                    .map_err(|(_, e)| vk_err("create vi gpl library", e))?[0]
            };
            self.cache_dirty.store(true, Ordering::Release);
            Ok(Arc::new(GplLib {
                device: Arc::clone(&self.device),
                pipeline: created,
            }))
        })
    }

    fn get_or_create_pre_rast_lib(
        &self,
        desc: &GraphicsPipelineDesc,
        layout: vk::PipelineLayout,
        is_mesh: bool,
    ) -> BackendResult<Arc<GplLib>> {
        let stage0 = if is_mesh {
            desc.ms
                .as_ref()
                .ok_or_else(|| BackendError::InvalidArgument("missing mesh shader".into()))?
        } else {
            desc.vs
                .as_ref()
                .ok_or_else(|| BackendError::InvalidArgument("missing vertex shader".into()))?
        };
        let key = PreRastKey {
            stage0_hash: stage0.hash,
            stage0_subgroup: stage0.required_subgroup_size,
            is_mesh,
            gs_hash: desc.gs.as_ref().map(|g| g.hash),
            rasterizer: rasterizer_key(&desc.rasterizer),
            layout_raw: layout.as_raw(),
        };
        self.pre_rast_libs.get_or_try_init(key, || {
            let (stage0_mod, wg_x) = create_shader_module_with_wg_x(&self.device, stage0)?;
            let gs_mod = match desc.gs.as_ref() {
                Some(gs) => match create_shader_module(&self.device, gs) {
                    Ok(m) => Some(m),
                    Err(e) => {
                        unsafe {
                            self.device.raw.destroy_shader_module(stage0_mod, None);
                        }
                        return Err(e);
                    }
                },
                None => None,
            };

            let mut req_sg0 = stage0.required_subgroup_size.filter(|&s| s > 0).map(|s| {
                vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(s)
            });
            let mut s0 = vk::PipelineShaderStageCreateInfo::default()
                .stage(if is_mesh {
                    vk::ShaderStageFlags::MESH_EXT
                } else {
                    vk::ShaderStageFlags::VERTEX
                })
                .module(stage0_mod)
                .name(c"main");
            if let Some(sg) = req_sg0.as_mut() {
                if is_mesh && wg_x.is_some_and(|lx| lx > 0 && lx % sg.required_subgroup_size == 0) {
                    s0 = s0.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
                }
                s0 = s0.push_next(sg);
            }

            let mut stages = vec![s0];
            if let Some(gm) = gs_mod {
                stages.push(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::GEOMETRY)
                        .module(gm)
                        .name(c"main"),
                );
            }

            let vp_state = vk::PipelineViewportStateCreateInfo::default();
            let mut depth_clip_state =
                vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default()
                    .depth_clip_enable(desc.rasterizer.depth_clip_enable != 0);
            let mut rast_state = build_rasterizer(&desc.rasterizer, self.device.has_depth_clip);
            if self.device.has_depth_clip {
                rast_state = rast_state.push_next(&mut depth_clip_state);
            }
            let dyn_states = [
                vk::DynamicState::VIEWPORT_WITH_COUNT,
                vk::DynamicState::SCISSOR_WITH_COUNT,
                vk::DynamicState::CULL_MODE,
                vk::DynamicState::FRONT_FACE,
                vk::DynamicState::DEPTH_BIAS_ENABLE,
                vk::DynamicState::DEPTH_BIAS,
            ];
            let dyn_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);

            let create_info = [vk::GraphicsPipelineCreateInfo::default()
                .flags(vk::PipelineCreateFlags::LIBRARY_KHR)
                .stages(&stages)
                .viewport_state(&vp_state)
                .rasterization_state(&rast_state)
                .dynamic_state(&dyn_state)
                .layout(layout)
                .push_next(&mut gpl_info)];

            let res = {
                let _slot = acquire_gfx_compile_slot();
                let (_cache_guard, cache) = self.current_cache();
                unsafe {
                    self.device
                        .raw
                        .create_graphics_pipelines(cache, &create_info, None)
                }
            };
            unsafe {
                self.device.raw.destroy_shader_module(stage0_mod, None);
                if let Some(gm) = gs_mod {
                    self.device.raw.destroy_shader_module(gm, None);
                }
            }
            let created = res.map_err(|(_, e)| vk_err("create pre-rast gpl library", e))?[0];
            self.cache_dirty.store(true, Ordering::Release);
            Ok(Arc::new(GplLib {
                device: Arc::clone(&self.device),
                pipeline: created,
            }))
        })
    }

    fn get_or_create_frag_lib(
        &self,
        desc: &GraphicsPipelineDesc,
        layout: vk::PipelineLayout,
    ) -> BackendResult<Arc<GplLib>> {
        let sample_count = desc.sample_desc.count.max(1);
        let norm_mask = normalize_sample_mask(desc.sample_mask, sample_count);
        let key = FragShaderKey {
            ps_hash: desc.ps.as_ref().map(|p| p.hash),
            ps_subgroup: desc.ps.as_ref().and_then(|p| p.required_subgroup_size),
            dsv_format: desc.dsv_format,
            sample_count,
            sample_mask: norm_mask,
            alpha_to_coverage: desc.blend.alpha_to_coverage_enable != 0,
            layout_raw: layout.as_raw(),
        };
        self.frag_libs.get_or_try_init(key, || {
            let ps_mod = match desc.ps.as_ref() {
                Some(ps) => Some(create_shader_module(&self.device, ps)?),
                None => None,
            };
            let mut req_sg = desc
                .ps
                .as_ref()
                .and_then(|p| p.required_subgroup_size)
                .filter(|&s| s > 0)
                .map(|s| {
                    vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                        .required_subgroup_size(s)
                });

            let mut stages = Vec::with_capacity(1);
            if let Some(pm) = ps_mod {
                let mut ps_stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(pm)
                    .name(c"main");
                if let Some(sg) = req_sg.as_mut() {
                    ps_stage = ps_stage.push_next(sg);
                }
                stages.push(ps_stage);
            }

            let ds_state = vk::PipelineDepthStencilStateCreateInfo::default();
            let sample_mask = [norm_mask];
            let ms_state = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(sample_count_flags(desc.sample_desc.count))
                .alpha_to_coverage_enable(desc.blend.alpha_to_coverage_enable != 0)
                .sample_mask(&sample_mask);

            let mut dyn_states = vec![
                vk::DynamicState::STENCIL_REFERENCE,
                vk::DynamicState::DEPTH_TEST_ENABLE,
                vk::DynamicState::DEPTH_WRITE_ENABLE,
                vk::DynamicState::DEPTH_COMPARE_OP,
                vk::DynamicState::STENCIL_TEST_ENABLE,
                vk::DynamicState::STENCIL_OP,
                vk::DynamicState::STENCIL_COMPARE_MASK,
                vk::DynamicState::STENCIL_WRITE_MASK,
            ];
            if self.device.caps.depth_bounds {
                dyn_states.push(vk::DynamicState::DEPTH_BOUNDS);
                dyn_states.push(vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE);
            }
            let dyn_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

            let (depth_fmt, stencil_fmt) = resolve_dsv_formats(desc.dsv_format);
            let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
                .depth_attachment_format(depth_fmt)
                .stencil_attachment_format(stencil_fmt);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);

            let create_info = [vk::GraphicsPipelineCreateInfo::default()
                .flags(vk::PipelineCreateFlags::LIBRARY_KHR)
                .stages(&stages)
                .depth_stencil_state(&ds_state)
                .multisample_state(&ms_state)
                .dynamic_state(&dyn_state)
                .layout(layout)
                .push_next(&mut rendering_info)
                .push_next(&mut gpl_info)];

            let res = {
                let _slot = acquire_gfx_compile_slot();
                let (_cache_guard, cache) = self.current_cache();
                unsafe {
                    self.device
                        .raw
                        .create_graphics_pipelines(cache, &create_info, None)
                }
            };
            if let Some(pm) = ps_mod {
                unsafe {
                    self.device.raw.destroy_shader_module(pm, None);
                }
            }
            let created = res.map_err(|(_, e)| vk_err("create frag gpl library", e))?[0];
            self.cache_dirty.store(true, Ordering::Release);
            Ok(Arc::new(GplLib {
                device: Arc::clone(&self.device),
                pipeline: created,
            }))
        })
    }

    fn get_or_create_frag_out_lib(
        &self,
        desc: &GraphicsPipelineDesc,
    ) -> BackendResult<Arc<GplLib>> {
        let sample_count = desc.sample_desc.count.max(1);
        let norm_mask = normalize_sample_mask(desc.sample_mask, sample_count);
        let key = FragOutputKey {
            rt_formats: desc.rt_formats,
            dsv_format: desc.dsv_format,
            blend: desc.blend,
            sample_count,
            sample_mask: norm_mask,
        };
        self.frag_out_libs.get_or_try_init(key, || {
            let num_rts = (desc.rt_formats.num_render_targets as usize).min(8);
            let color_formats: Vec<vk::Format> = (0..num_rts)
                .map(|i| dxgi_to_vk_format(desc.rt_formats.rt_formats[i], false))
                .collect();
            let (depth_fmt, stencil_fmt) = resolve_dsv_formats(desc.dsv_format);
            let blend_attachments = build_blend_attachments(&desc.blend, num_rts);
            let blend_state = build_color_blend_state(&desc.blend, &blend_attachments);
            let sample_mask = [norm_mask];
            let ms_state = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(sample_count_flags(desc.sample_desc.count))
                .alpha_to_coverage_enable(desc.blend.alpha_to_coverage_enable != 0)
                .sample_mask(&sample_mask);
            let dyn_states = [vk::DynamicState::BLEND_CONSTANTS];
            let dyn_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
            let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&color_formats)
                .depth_attachment_format(depth_fmt)
                .stencil_attachment_format(stencil_fmt);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);

            let create_info = [vk::GraphicsPipelineCreateInfo::default()
                .flags(vk::PipelineCreateFlags::LIBRARY_KHR)
                .color_blend_state(&blend_state)
                .multisample_state(&ms_state)
                .dynamic_state(&dyn_state)
                .push_next(&mut rendering_info)
                .push_next(&mut gpl_info)];

            let (_cache_guard, cache) = self.current_cache();
            let created = unsafe {
                self.device
                    .raw
                    .create_graphics_pipelines(cache, &create_info, None)
                    .map_err(|(_, e)| vk_err("create frag-out gpl library", e))?[0]
            };
            self.cache_dirty.store(true, Ordering::Release);
            Ok(Arc::new(GplLib {
                device: Arc::clone(&self.device),
                pipeline: created,
            }))
        })
    }

    fn create_monolithic_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc,
        layout: vk::PipelineLayout,
        is_mesh: bool,
    ) -> BackendResult<vk::Pipeline> {
        let stage0 = if is_mesh {
            desc.ms
                .as_ref()
                .ok_or_else(|| BackendError::InvalidArgument("missing mesh shader".into()))?
        } else {
            desc.vs
                .as_ref()
                .ok_or_else(|| BackendError::InvalidArgument("missing vertex shader".into()))?
        };
        let (stage0_mod, wg_x) = create_shader_module_with_wg_x(&self.device, stage0)?;
        let gs_mod = match desc.gs.as_ref() {
            Some(gs) => match create_shader_module(&self.device, gs) {
                Ok(m) => Some(m),
                Err(e) => {
                    unsafe {
                        self.device.raw.destroy_shader_module(stage0_mod, None);
                    }
                    return Err(e);
                }
            },
            None => None,
        };
        let ps_mod = match desc.ps.as_ref() {
            Some(ps) => match create_shader_module(&self.device, ps) {
                Ok(m) => Some(m),
                Err(e) => {
                    unsafe {
                        self.device.raw.destroy_shader_module(stage0_mod, None);
                        if let Some(gm) = gs_mod {
                            self.device.raw.destroy_shader_module(gm, None);
                        }
                    }
                    return Err(e);
                }
            },
            None => None,
        };

        let mut req_sg0 = stage0.required_subgroup_size.filter(|&s| s > 0).map(|s| {
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(s)
        });
        let mut req_sg_ps = desc
            .ps
            .as_ref()
            .and_then(|p| p.required_subgroup_size)
            .filter(|&s| s > 0)
            .map(|s| {
                vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(s)
            });

        let mut stages = Vec::with_capacity(3);
        let mut s0 = vk::PipelineShaderStageCreateInfo::default()
            .stage(if is_mesh {
                vk::ShaderStageFlags::MESH_EXT
            } else {
                vk::ShaderStageFlags::VERTEX
            })
            .module(stage0_mod)
            .name(c"main");
        if let Some(sg) = req_sg0.as_mut() {
            if is_mesh && wg_x.is_some_and(|lx| lx > 0 && lx % sg.required_subgroup_size == 0) {
                s0 = s0.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
            s0 = s0.push_next(sg);
        }
        stages.push(s0);

        if let Some(gm) = gs_mod {
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::GEOMETRY)
                    .module(gm)
                    .name(c"main"),
            );
        }
        if let Some(pm) = ps_mod {
            let mut ps_stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(pm)
                .name(c"main");
            if let Some(sg) = req_sg_ps.as_mut() {
                ps_stage = ps_stage.push_next(sg);
            }
            stages.push(ps_stage);
        }

        let (bindings, attrs, divisors) = build_vertex_input(&desc.input_layout);
        let mut div_info = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
            .vertex_binding_divisors(&divisors);
        let mut vi_state = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attrs);
        if !divisors.is_empty() && self.device.has_vertex_attr_divisor {
            vi_state = vi_state.push_next(&mut div_info);
        }
        let strip_cut = desc.strip_cut != IndexStripCut::Disabled;
        let (ia_topo, ia_restart) = resolve_ia_topology(desc.topology_type, strip_cut);
        let ia_state = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(ia_topo)
            .primitive_restart_enable(ia_restart);
        let vp_state = vk::PipelineViewportStateCreateInfo::default();
        let mut depth_clip_state = vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default()
            .depth_clip_enable(desc.rasterizer.depth_clip_enable != 0);
        let mut rast_state = build_rasterizer(&desc.rasterizer, self.device.has_depth_clip);
        if self.device.has_depth_clip {
            rast_state = rast_state.push_next(&mut depth_clip_state);
        }
        let sample_mask = [desc.sample_mask];
        let ms_state = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(sample_count_flags(desc.sample_desc.count))
            .alpha_to_coverage_enable(desc.blend.alpha_to_coverage_enable != 0)
            .sample_mask(&sample_mask);
        let ds_state = build_depth_stencil(&desc.depth_stencil, self.device.caps.depth_bounds);

        let num_rts = (desc.rt_formats.num_render_targets as usize).min(8);
        let color_formats: Vec<vk::Format> = (0..num_rts)
            .map(|i| dxgi_to_vk_format(desc.rt_formats.rt_formats[i], false))
            .collect();
        let (depth_fmt, stencil_fmt) = resolve_dsv_formats(desc.dsv_format);
        let blend_attachments = build_blend_attachments(&desc.blend, num_rts);
        let blend_state = build_color_blend_state(&desc.blend, &blend_attachments);

        let mut dyn_states = vec![
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::CULL_MODE,
            vk::DynamicState::FRONT_FACE,
            vk::DynamicState::DEPTH_BIAS_ENABLE,
            vk::DynamicState::DEPTH_BIAS,
            vk::DynamicState::DEPTH_TEST_ENABLE,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
            vk::DynamicState::DEPTH_COMPARE_OP,
            vk::DynamicState::STENCIL_TEST_ENABLE,
            vk::DynamicState::STENCIL_OP,
            vk::DynamicState::STENCIL_COMPARE_MASK,
            vk::DynamicState::STENCIL_WRITE_MASK,
        ];
        if !is_mesh {
            dyn_states.push(vk::DynamicState::PRIMITIVE_TOPOLOGY);
            dyn_states.push(vk::DynamicState::PRIMITIVE_RESTART_ENABLE);
            dyn_states.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
        }
        if self.device.caps.depth_bounds {
            dyn_states.push(vk::DynamicState::DEPTH_BOUNDS);
            dyn_states.push(vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE);
        }
        let dyn_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(depth_fmt)
            .stencil_attachment_format(stencil_fmt);

        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .viewport_state(&vp_state)
            .rasterization_state(&rast_state)
            .multisample_state(&ms_state)
            .depth_stencil_state(&ds_state)
            .color_blend_state(&blend_state)
            .dynamic_state(&dyn_state)
            .layout(layout)
            .push_next(&mut rendering_info);
        if !is_mesh {
            info = info
                .vertex_input_state(&vi_state)
                .input_assembly_state(&ia_state);
        }

        let res = {
            let _slot = acquire_gfx_compile_slot();
            let (_cache_guard, cache) = self.current_cache();
            unsafe {
                self.device
                    .raw
                    .create_graphics_pipelines(cache, &[info], None)
            }
        };
        unsafe {
            self.device.raw.destroy_shader_module(stage0_mod, None);
            if let Some(gm) = gs_mod {
                self.device.raw.destroy_shader_module(gm, None);
            }
            if let Some(pm) = ps_mod {
                self.device.raw.destroy_shader_module(pm, None);
            }
        }
        let vk_pipeline = res
            .map_err(|(_, e)| vk_err("create monolithic graphics pipeline", e))?
            .into_iter()
            .next()
            .ok_or_else(|| BackendError::Other("empty graphics pipeline result".into()))?;
        self.cache_dirty.store(true, Ordering::Release);
        Ok(vk_pipeline)
    }
}

impl Drop for PipelineManager {
    fn drop(&mut self) {
        self.pipeline_cache_flush();
        for entry in self.pipelines.drain_all() {
            self.destroy_pipeline_entry(entry);
        }
        self.compute_libs.clear();
        self.vi_libs.clear();
        self.pre_rast_libs.clear();
        self.frag_libs.clear();
        self.frag_out_libs.clear();
        let _ = self.cache.write().unwrap_or_else(|e| e.into_inner()).take();
    }
}

const SPIRV_MAGIC: u32 = 0x0723_0203;

fn should_validate_spirv() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("LARP_VK_VALIDATE_SPIRV").as_deref() == Ok("1"))
}

fn validate_spirv_with_tool(bytes: &[u8], hash: u64) -> BackendResult<()> {
    let mut child = Command::new("/usr/bin/spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| BackendError::Other(format!("failed to spawn /usr/bin/spirv-val: {e}")))?;

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(bytes);
    }
    let output = child
        .wait_with_output()
        .map_err(|e| BackendError::Other(format!("failed waiting on /usr/bin/spirv-val: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let msg = if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            stderr.trim()
        };
        return Err(BackendError::InvalidArgument(format!(
            "spirv-val failed (hash={hash:#018x}): {msg}"
        )));
    }
    Ok(())
}

fn spirv_workgroup_size_x(words: &[u32]) -> Option<u32> {
    if words.len() < 5 {
        return None;
    }
    let mut local_size_x_id: Option<u32> = None;
    let mut i = 5;
    while i < words.len() {
        let head = words[i];
        let op = head & 0xFFFF;
        let wc = (head >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == 16 && wc >= 6 && words[i + 2] == 17 {
            return Some(words[i + 3]);
        }
        if op == 331 && wc >= 6 && words[i + 2] == 38 {
            local_size_x_id = Some(words[i + 3]);
        }
        i += wc;
    }
    let target_id = local_size_x_id?;
    let mut j = 5;
    while j < words.len() {
        let head = words[j];
        let op = head & 0xFFFF;
        let wc = (head >> 16) as usize;
        if wc == 0 || j + wc > words.len() {
            break;
        }
        if op == 43 && wc == 4 && words[j + 2] == target_id {
            return Some(words[j + 3]);
        }
        j += wc;
    }
    None
}

fn create_shader_module(
    device: &VkDevice,
    bytecode: &ShaderBytecode,
) -> BackendResult<vk::ShaderModule> {
    create_shader_module_with_wg_x(device, bytecode).map(|(m, _)| m)
}

fn create_shader_module_with_wg_x(
    device: &VkDevice,
    bytecode: &ShaderBytecode,
) -> BackendResult<(vk::ShaderModule, Option<u32>)> {
    if bytecode.bytes.len() < 20 || bytecode.bytes.len() % 4 != 0 {
        return Err(BackendError::InvalidArgument(format!(
            "invalid SPIR-V byte length: {} (hash={:#018x})",
            bytecode.bytes.len(),
            bytecode.hash,
        )));
    }
    let magic = u32::from_le_bytes([
        bytecode.bytes[0],
        bytecode.bytes[1],
        bytecode.bytes[2],
        bytecode.bytes[3],
    ]);
    if magic != SPIRV_MAGIC {
        return Err(BackendError::InvalidArgument(format!(
            "invalid SPIR-V magic: {magic:#010x} (expected {SPIRV_MAGIC:#010x}, len={}, hash={:#018x})",
            bytecode.bytes.len(),
            bytecode.hash,
        )));
    }
    if should_validate_spirv() {
        validate_spirv_with_tool(&bytecode.bytes, bytecode.hash)?;
    }
    let words: Vec<u32> = bytecode
        .bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let wg_x = spirv_workgroup_size_x(&words);
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    let module = unsafe {
        device
            .raw
            .create_shader_module(&info, None)
            .map_err(|e| vk_err("create shader module", e))?
    };
    Ok((module, wg_x))
}

fn build_vertex_input(
    elements: &[InputElement],
) -> (
    Vec<vk::VertexInputBindingDescription>,
    Vec<vk::VertexInputAttributeDescription>,
    Vec<vk::VertexInputBindingDivisorDescriptionKHR>,
) {
    let mut bindings_map: FxHashMap<u32, vk::VertexInputBindingDescription> = FxHashMap::default();
    let mut divisors_map: FxHashMap<u32, u32> = FxHashMap::default();
    let mut running_offsets: FxHashMap<u32, u32> = FxHashMap::default();
    let mut attrs = Vec::with_capacity(elements.len());

    for (idx, elem) in elements.iter().enumerate() {
        if elem.format == DxgiFormat::UNKNOWN {
            continue;
        }
        let fmt_bytes = dxgi_format_bytes(elem.format);
        let offset = if elem.aligned_byte_offset == u32::MAX {
            *running_offsets.get(&elem.input_slot).unwrap_or(&0)
        } else {
            elem.aligned_byte_offset
        };
        running_offsets.insert(elem.input_slot, offset.saturating_add(fmt_bytes));

        bindings_map.entry(elem.input_slot).or_insert_with(|| {
            let input_rate = if elem.input_slot_class == 1 {
                vk::VertexInputRate::INSTANCE
            } else {
                vk::VertexInputRate::VERTEX
            };
            vk::VertexInputBindingDescription::default()
                .binding(elem.input_slot)
                .stride(0)
                .input_rate(input_rate)
        });
        if elem.input_slot_class == 1 && elem.instance_data_step_rate != 1 {
            divisors_map
                .entry(elem.input_slot)
                .or_insert(elem.instance_data_step_rate);
        }

        attrs.push(
            vk::VertexInputAttributeDescription::default()
                .location(idx as u32)
                .binding(elem.input_slot)
                .format(dxgi_to_vk_format(elem.format, false))
                .offset(offset),
        );
    }

    let mut bindings: Vec<vk::VertexInputBindingDescription> = bindings_map.into_values().collect();
    bindings.sort_by_key(|b| b.binding);
    let mut divisors: Vec<vk::VertexInputBindingDivisorDescriptionKHR> = divisors_map
        .into_iter()
        .map(|(binding, divisor)| {
            vk::VertexInputBindingDivisorDescriptionKHR::default()
                .binding(binding)
                .divisor(divisor)
        })
        .collect();
    divisors.sort_by_key(|d| d.binding);
    (bindings, attrs, divisors)
}

fn resolve_ia_topology(
    topology_type: PrimitiveTopologyType,
    strip_cut: bool,
) -> (vk::PrimitiveTopology, bool) {
    if strip_cut {
        match topology_type {
            PrimitiveTopologyType::Line => (vk::PrimitiveTopology::LINE_STRIP, true),
            PrimitiveTopologyType::Triangle => (vk::PrimitiveTopology::TRIANGLE_STRIP, true),
            _ => (d3d12_topology_type(topology_type), false),
        }
    } else {
        (d3d12_topology_type(topology_type), false)
    }
}

fn build_rasterizer<'a>(
    r: &RasterizerDesc,
    has_depth_clip: bool,
) -> vk::PipelineRasterizationStateCreateInfo<'a> {
    let polygon_mode = if r.fill_mode == 2 {
        vk::PolygonMode::LINE
    } else {
        vk::PolygonMode::FILL
    };
    let cull_mode = match r.cull_mode {
        2 => vk::CullModeFlags::FRONT,
        3 => vk::CullModeFlags::BACK,
        _ => vk::CullModeFlags::NONE,
    };
    let front_face = if r.front_counter_clockwise != 0 {
        vk::FrontFace::COUNTER_CLOCKWISE
    } else {
        vk::FrontFace::CLOCKWISE
    };
    let depth_bias_enable = r.depth_bias != 0 || r.slope_scaled_depth_bias != 0.0;
    vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(if has_depth_clip {
            true
        } else {
            r.depth_clip_enable == 0
        })
        .rasterizer_discard_enable(false)
        .polygon_mode(polygon_mode)
        .cull_mode(cull_mode)
        .front_face(front_face)
        .depth_bias_enable(depth_bias_enable)
        .depth_bias_constant_factor(r.depth_bias as f32)
        .depth_bias_clamp(r.depth_bias_clamp)
        .depth_bias_slope_factor(r.slope_scaled_depth_bias)
        .line_width(1.0)
}

fn rasterizer_key(r: &RasterizerDesc) -> RasterizerKey {
    RasterizerKey {
        fill_mode: r.fill_mode,
        depth_clip_enable: r.depth_clip_enable != 0,
    }
}

fn build_depth_stencil(
    ds: &DepthStencilDesc1,
    device_depth_bounds: bool,
) -> vk::PipelineDepthStencilStateCreateInfo<'static> {
    let base = &ds.base;
    vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(base.depth_enable != 0)
        .depth_write_enable(base.depth_write_mask != 0)
        .depth_compare_op(d3d12_compare_op(base.depth_func))
        .depth_bounds_test_enable(ds.depth_bounds_test_enable != 0 && device_depth_bounds)
        .stencil_test_enable(base.stencil_enable != 0)
        .front(d3d12_stencil_op_state(
            &base.front_face,
            base.stencil_read_mask,
            base.stencil_write_mask,
        ))
        .back(d3d12_stencil_op_state(
            &base.back_face,
            base.stencil_read_mask,
            base.stencil_write_mask,
        ))
}

fn d3d12_stencil_op_state(
    op: &DepthStencilOpDesc,
    read_mask: u8,
    write_mask: u8,
) -> vk::StencilOpState {
    vk::StencilOpState::default()
        .fail_op(d3d12_stencil_op(op.stencil_fail_op))
        .pass_op(d3d12_stencil_op(op.stencil_pass_op))
        .depth_fail_op(d3d12_stencil_op(op.stencil_depth_fail_op))
        .compare_op(d3d12_compare_op(op.stencil_func))
        .compare_mask(read_mask as u32)
        .write_mask(write_mask as u32)
        .reference(0)
}

fn build_blend_attachments(
    blend: &BlendDesc,
    num_rts: usize,
) -> Vec<vk::PipelineColorBlendAttachmentState> {
    (0..num_rts)
        .map(|i| {
            let rt = if blend.independent_blend_enable != 0 {
                &blend.render_target[i]
            } else {
                &blend.render_target[0]
            };
            vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(rt.blend_enable != 0)
                .src_color_blend_factor(d3d12_blend_factor(rt.src_blend))
                .dst_color_blend_factor(d3d12_blend_factor(rt.dest_blend))
                .color_blend_op(d3d12_blend_op(rt.blend_op))
                .src_alpha_blend_factor(d3d12_blend_factor(rt.src_blend_alpha))
                .dst_alpha_blend_factor(d3d12_blend_factor(rt.dest_blend_alpha))
                .alpha_blend_op(d3d12_blend_op(rt.blend_op_alpha))
                .color_write_mask(vk::ColorComponentFlags::from_raw(
                    (rt.render_target_write_mask & 0xF) as u32,
                ))
        })
        .collect()
}

fn build_color_blend_state<'a>(
    blend: &BlendDesc,
    attachments: &'a [vk::PipelineColorBlendAttachmentState],
) -> vk::PipelineColorBlendStateCreateInfo<'a> {
    let logic_op_enable = !attachments.is_empty() && blend.render_target[0].logic_op_enable != 0;
    vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(logic_op_enable)
        .logic_op(d3d12_logic_op(blend.render_target[0].logic_op))
        .attachments(attachments)
}

fn resolve_dsv_formats(dsv: DxgiFormat) -> (vk::Format, vk::Format) {
    if dsv == DxgiFormat::UNKNOWN || !is_depth_dxgi(dsv) {
        return (vk::Format::UNDEFINED, vk::Format::UNDEFINED);
    }
    let fmt = dxgi_to_vk_format(dsv, true);
    let aspect = vk_format_aspect(fmt);
    let stencil = if aspect.contains(vk::ImageAspectFlags::STENCIL) {
        fmt
    } else {
        vk::Format::UNDEFINED
    };
    (fmt, stencil)
}

fn normalize_sample_mask(sample_mask: u32, sample_count: u32) -> u32 {
    let mask_bits = if sample_count >= 32 {
        u32::MAX
    } else {
        (1u32 << sample_count) - 1
    };
    sample_mask & mask_bits
}

fn sample_count_flags(count: u32) -> vk::SampleCountFlags {
    match count {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        16 => vk::SampleCountFlags::TYPE_16,
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

fn d3d12_topology_type(t: PrimitiveTopologyType) -> vk::PrimitiveTopology {
    match t {
        PrimitiveTopologyType::Point => vk::PrimitiveTopology::POINT_LIST,
        PrimitiveTopologyType::Line => vk::PrimitiveTopology::LINE_LIST,
        PrimitiveTopologyType::Patch => vk::PrimitiveTopology::PATCH_LIST,
        PrimitiveTopologyType::Triangle
        | PrimitiveTopologyType::Rectangles
        | PrimitiveTopologyType::Undefined => vk::PrimitiveTopology::TRIANGLE_LIST,
    }
}

fn d3d12_compare_op(func: u32) -> vk::CompareOp {
    match func {
        1 => vk::CompareOp::NEVER,
        2 => vk::CompareOp::LESS,
        3 => vk::CompareOp::EQUAL,
        4 => vk::CompareOp::LESS_OR_EQUAL,
        5 => vk::CompareOp::GREATER,
        6 => vk::CompareOp::NOT_EQUAL,
        7 => vk::CompareOp::GREATER_OR_EQUAL,
        8 => vk::CompareOp::ALWAYS,
        _ => vk::CompareOp::ALWAYS,
    }
}

fn d3d12_stencil_op(op: u32) -> vk::StencilOp {
    match op {
        1 => vk::StencilOp::KEEP,
        2 => vk::StencilOp::ZERO,
        3 => vk::StencilOp::REPLACE,
        4 => vk::StencilOp::INCREMENT_AND_CLAMP,
        5 => vk::StencilOp::DECREMENT_AND_CLAMP,
        6 => vk::StencilOp::INVERT,
        7 => vk::StencilOp::INCREMENT_AND_WRAP,
        8 => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => vk::StencilOp::KEEP,
    }
}

fn d3d12_blend_factor(b: u32) -> vk::BlendFactor {
    match b {
        1 => vk::BlendFactor::ZERO,
        2 => vk::BlendFactor::ONE,
        3 => vk::BlendFactor::SRC_COLOR,
        4 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        5 => vk::BlendFactor::SRC_ALPHA,
        6 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        7 => vk::BlendFactor::DST_ALPHA,
        8 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        9 => vk::BlendFactor::DST_COLOR,
        10 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        11 => vk::BlendFactor::SRC_ALPHA_SATURATE,
        14 => vk::BlendFactor::CONSTANT_COLOR,
        15 => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        16 => vk::BlendFactor::SRC1_COLOR,
        17 => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        18 => vk::BlendFactor::SRC1_ALPHA,
        19 => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        20 => vk::BlendFactor::CONSTANT_ALPHA,
        21 => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        _ => vk::BlendFactor::ONE,
    }
}

fn d3d12_blend_op(op: u32) -> vk::BlendOp {
    match op {
        1 => vk::BlendOp::ADD,
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}

fn d3d12_logic_op(op: u32) -> vk::LogicOp {
    match op {
        0 => vk::LogicOp::CLEAR,
        1 => vk::LogicOp::SET,
        2 => vk::LogicOp::COPY,
        3 => vk::LogicOp::COPY_INVERTED,
        4 => vk::LogicOp::NO_OP,
        5 => vk::LogicOp::INVERT,
        6 => vk::LogicOp::AND,
        7 => vk::LogicOp::NAND,
        8 => vk::LogicOp::OR,
        9 => vk::LogicOp::NOR,
        10 => vk::LogicOp::XOR,
        11 => vk::LogicOp::EQUIVALENT,
        12 => vk::LogicOp::AND_REVERSE,
        13 => vk::LogicOp::AND_INVERTED,
        14 => vk::LogicOp::OR_REVERSE,
        15 => vk::LogicOp::OR_INVERTED,
        _ => vk::LogicOp::NO_OP,
    }
}

fn dxgi_format_bytes(fmt: DxgiFormat) -> u32 {
    match fmt.0 {
        1..=4 => 16,
        5..=8 => 12,
        9..=18 => 8,
        19..=22 => 8,
        23..=47 => 4,
        48..=59 => 2,
        60..=65 => 1,
        67..=69 => 4,
        85..=86 => 2,
        87..=93 => 4,
        115 => 2,
        116..=117 => 4,
        189 => 4,
        190 => 1,
        191 => 4,
        _ => 4,
    }
}

fn vk_cache_header_valid(
    header: &[u8; 32],
    file_len: u64,
    expected_vendor_id: u32,
    expected_device_id: u32,
    expected_uuid: &[u8; 16],
) -> bool {
    let header_size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
    let ver = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    let vendor = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
    let dev_id = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
    let uuid = &header[16..32];
    header_size >= 32
        && u64::from(header_size) <= file_len
        && ver == vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32
        && vendor == expected_vendor_id
        && dev_id == expected_device_id
        && uuid == expected_uuid
}

fn read_valid_pipeline_cache(
    path: &Path,
    expected_vendor_id: u32,
    expected_device_id: u32,
    expected_uuid: &[u8; 16],
) -> Option<Vec<u8>> {
    let mut file = std::fs::File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();
    if file_len < 32 {
        return None;
    }
    let mut header = [0u8; 32];
    if file.read_exact(&mut header).is_err() {
        return None;
    }
    if !vk_cache_header_valid(
        &header,
        file_len,
        expected_vendor_id,
        expected_device_id,
        expected_uuid,
    ) {
        let header_size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
        let ver = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
        let vendor = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
        let dev_id = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
        tracing::warn!(
            path = %path.display(),
            header_size,
            ver,
            vendor = format_args!("{vendor:#x}"),
            dev_id = format_args!("{dev_id:#x}"),
            "discarding mismatched Vulkan pipeline cache header"
        );
        return None;
    }
    let cap = usize::try_from(file_len).ok()?;
    let mut bytes = Vec::with_capacity(cap);
    bytes.extend_from_slice(&header);
    file.read_to_end(&mut bytes).ok()?;
    Some(bytes)
}

fn uuid_hex(uuid: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for &b in uuid {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn pipeline_cache_key(uuid: &[u8; 16], has_maintenance8: bool) -> String {
    let hex = uuid_hex(uuid);
    if has_maintenance8 {
        format!("{hex}-maint8")
    } else {
        hex
    }
}

fn pipeline_cache_path(dir: &Path, uuid: &[u8; 16], has_maintenance8: bool) -> PathBuf {
    let key = pipeline_cache_key(uuid, has_maintenance8);
    dir.join(format!("vk-pipeline-cache-{key}.bin"))
}

fn load_initial_pipeline_cache(
    dir: &Path,
    vendor_id: u32,
    device_id: u32,
    uuid: &[u8; 16],
    has_maintenance8: bool,
) -> (PathBuf, Option<Vec<u8>>) {
    let path = pipeline_cache_path(dir, uuid, has_maintenance8);
    let legacy_path = dir.join("vk-pipeline-cache.bin");
    let initial = read_valid_pipeline_cache(&path, vendor_id, device_id, uuid).or_else(|| {
        if has_maintenance8 {
            return None;
        }
        read_valid_pipeline_cache(&legacy_path, vendor_id, device_id, uuid)
    });
    (path, initial)
}

fn should_skip_cache_shrink(loaded_bytes: u64, disk_bytes: u64, new_bytes: u64) -> bool {
    loaded_bytes > 0 && disk_bytes > 0 && new_bytes < loaded_bytes.max(disk_bytes)
}

fn vk_err(op: &str, err: vk::Result) -> BackendError {
    BackendError::Driver {
        code: err.as_raw() as i64,
        message: format!("{op}: {err:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        FxHashMap, PipelineId, load_initial_pipeline_cache, make_pipeline_id,
        pipeline_cache_path, pipeline_id_parts, should_skip_cache_shrink, vk_cache_header_valid,
    };

    fn make_cache_header(
        header_size: u32,
        ver: u32,
        vendor: u32,
        device: u32,
        uuid: [u8; 16],
    ) -> [u8; 32] {
        let mut h = [0u8; 32];
        h[0..4].copy_from_slice(&header_size.to_le_bytes());
        h[4..8].copy_from_slice(&ver.to_le_bytes());
        h[8..12].copy_from_slice(&vendor.to_le_bytes());
        h[12..16].copy_from_slice(&device.to_le_bytes());
        h[16..32].copy_from_slice(&uuid);
        h
    }

    #[test]
    fn pipeline_cache_header_validation() {
        let uuid = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let valid = make_cache_header(32, 1, 0x10DE, 0x2684, uuid);
        assert!(vk_cache_header_valid(&valid, 64, 0x10DE, 0x2684, &uuid));
        assert!(vk_cache_header_valid(&valid, 32, 0x10DE, 0x2684, &uuid));
        let bad_size = make_cache_header(16, 1, 0x10DE, 0x2684, uuid);
        assert!(!vk_cache_header_valid(&bad_size, 64, 0x10DE, 0x2684, &uuid));
        let oversize = make_cache_header(128, 1, 0x10DE, 0x2684, uuid);
        assert!(!vk_cache_header_valid(&oversize, 64, 0x10DE, 0x2684, &uuid));
        let bad_ver = make_cache_header(32, 2, 0x10DE, 0x2684, uuid);
        assert!(!vk_cache_header_valid(&bad_ver, 64, 0x10DE, 0x2684, &uuid));
        assert!(!vk_cache_header_valid(&valid, 64, 0x1002, 0x2684, &uuid));
        assert!(!vk_cache_header_valid(&valid, 64, 0x10DE, 0x2685, &uuid));
        let mut other_uuid = uuid;
        other_uuid[15] ^= 0xFF;
        assert!(!vk_cache_header_valid(&valid, 64, 0x10DE, 0x2684, &other_uuid));
    }

    #[test]
    fn pipeline_cache_shrink_guard() {
        assert!(should_skip_cache_shrink(1_500_000_000, 1_500_000_000, 98_000_000));
        assert!(should_skip_cache_shrink(1_500_000_000, 1_600_000_000, 1_550_000_000));
        assert!(!should_skip_cache_shrink(1_500_000_000, 1_500_000_000, 1_500_000_000));
        assert!(!should_skip_cache_shrink(1_500_000_000, 1_500_000_000, 1_600_000_000));
        assert!(!should_skip_cache_shrink(0, 1_500_000_000, 98_000_000));
        assert!(!should_skip_cache_shrink(1_500_000_000, 0, 98_000_000));
        assert!(!should_skip_cache_shrink(0, 0, 98_000_000));
    }

    #[test]
    fn pipeline_id_slot_mapping_preserves_nonzero_index() {
        let id = make_pipeline_id(0, 1);
        assert_eq!(id.index(), 1);
        assert_eq!(pipeline_id_parts(id), (0, 1));
        let recycled = make_pipeline_id(42, 7);
        assert_eq!(recycled.index(), 43);
        assert_eq!(pipeline_id_parts(recycled), (42, 7));
        let sentinel = PipelineId::from_parts(0, 1);
        assert_eq!(pipeline_id_parts(sentinel), (u32::MAX, 0));
    }

    #[test]
    fn fx_hashmap_roundtrip() {
        let mut map: FxHashMap<PipelineId, u32> = FxHashMap::default();
        for slot in 0..64u32 {
            let id = make_pipeline_id(slot, 1);
            map.insert(id, slot * 10);
        }
        assert_eq!(map.len(), 64);
        for slot in 0..64u32 {
            let id = make_pipeline_id(slot, 1);
            assert_eq!(map.get(&id), Some(&(slot * 10)));
        }
        let removed = make_pipeline_id(7, 1);
        assert_eq!(map.remove(&removed), Some(70));
        assert_eq!(map.get(&removed), None);
    }

    #[test]
    fn pipeline_cache_maint8_isolates_filename_and_blocks_legacy_fallback() {
        let dir = std::env::temp_dir().join(format!(
            "larp-vk-maint8-cache-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let uuid = [0x10u8, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0, 0xf0, 0x01];
        let path_m0 = pipeline_cache_path(&dir, &uuid, false);
        let path_m1 = pipeline_cache_path(&dir, &uuid, true);
        assert_ne!(path_m0, path_m1);
        assert!(path_m1.file_name().unwrap().to_str().unwrap().contains("maint8"));
        assert!(!path_m0.file_name().unwrap().to_str().unwrap().contains("maint8"));

        let mut legacy_blob = make_cache_header(32, 1, 0x10DE, 0x2684, uuid).to_vec();
        legacy_blob.extend_from_slice(b"legacy-non-maint8");
        std::fs::write(dir.join("vk-pipeline-cache.bin"), &legacy_blob).unwrap();

        let (got_path_m1, got_data_m1) =
            load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, true);
        assert_eq!(got_path_m1, path_m1);
        assert!(got_data_m1.is_none());

        let (got_path_m0, got_data_m0) =
            load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, false);
        assert_eq!(got_path_m0, path_m0);
        assert_eq!(got_data_m0.as_deref(), Some(legacy_blob.as_slice()));

        let mut maint8_blob = make_cache_header(32, 1, 0x10DE, 0x2684, uuid).to_vec();
        maint8_blob.extend_from_slice(b"maint8-cache");
        std::fs::write(&path_m1, &maint8_blob).unwrap();

        let (_, loaded_m1) = load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, true);
        assert_eq!(loaded_m1.as_deref(), Some(maint8_blob.as_slice()));

        let _ = std::fs::remove_dir_all(&dir);
    }
}

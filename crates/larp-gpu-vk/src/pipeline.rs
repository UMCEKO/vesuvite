use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::Instant;

use ash::vk;
use ash::vk::Handle as _;
use larp_gpu_abi::{
    BackendError, BackendResult, BlendDesc, CmdSigHandle, ComputePipelineDesc, DepthStencilDesc1,
    DepthStencilOpDesc, DxgiFormat, GraphicsPipelineDesc, IndexStripCut, IndirectKind,
    InputElement, PipelineId, PrimitiveTopologyType, RasterizerDesc, ShaderBytecode,
};

use super::descriptors::{DescriptorManager, SamplerSetBind};
use super::device::VkDevice;
use super::handles::HandleTable;
use super::resource::{dxgi_to_vk_format, is_depth_dxgi, vk_format_aspect};

mod api;
mod binary_store;
mod compile;
mod helpers;
mod load;
mod lto;
mod private_cache;
mod smi;
#[cfg(test)]
mod tests;

use binary_store::{PipelineBinaryStore, StoredKind};
use helpers::*;
use larp_gpu_abi::pipeline::CompileScope;
use load::{CacheLoadLatch, LoadGuard, LoadJob, MappedCacheFile};
pub(crate) use private_cache::{current_compile_scope, set_compile_scope};
use private_cache::{CacheLease, PrivateCachePool, VkCacheOps};

pub(super) const LTO_INELIGIBLE: u8 = 0;
pub(super) const LTO_PENDING: u8 = 1;
pub(super) const LTO_QUEUED: u8 = 2;
pub(super) const LTO_DONE: u8 = 3;
pub(super) const LTO_FAILED: u8 = 4;

type VkCacheLease<'a> = CacheLease<'a, VkCacheOps, Arc<OwnedPipelineCache>>;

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
    pub depth_clip_enable: bool,
    pub polygon_mode: vk::PolygonMode,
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
            depth_clip_enable: true,
            polygon_mode: vk::PolygonMode::FILL,
        }
    }
}

impl DynamicGraphicsState {
    fn from_desc(
        desc: &GraphicsPipelineDesc,
        device_depth_bounds: bool,
        eds3: crate::device::Eds3Caps,
    ) -> Self {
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
            depth_clip_enable: !eds3.depth_clip || r.depth_clip_enable != 0,
            polygon_mode: if eds3.polygon_mode {
                d3d12_polygon_mode(r.fill_mode)
            } else {
                vk::PolygonMode::FILL
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PipelineBindingInfo {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub bind_point: vk::PipelineBindPoint,
    pub set1: Option<SamplerSetBind>,
    pub set2: Option<SamplerSetBind>,
    pub is_mesh: bool,
    pub strip_cut: IndexStripCut,
    pub dyn_state: Option<DynamicGraphicsState>,
}

#[derive(Clone, Copy, Debug)]
pub struct CmdSigInfo {
    pub kind: IndirectKind,
    pub byte_stride: u32,
}

pub(super) struct PipelineEntry {
    pub(super) pipeline: AtomicU64,
    pub(super) layout: vk::PipelineLayout,
    pub(super) bind_point: vk::PipelineBindPoint,
    pub(super) set1: Option<SamplerSetBind>,
    pub(super) set2: Option<SamplerSetBind>,
    pub(super) is_mesh: bool,
    pub(super) strip_cut: IndexStripCut,
    pub(super) dyn_state: Option<DynamicGraphicsState>,
    pub(super) owned: Option<Arc<GplLib>>,
    pub(super) retired: Mutex<Vec<vk::Pipeline>>,
    pub(super) gpl_libs: Mutex<Vec<Arc<GplLib>>>,
    pub(super) lto: AtomicU8,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct RasterizerKey {
    pub(super) fill_mode: u32,
    pub(super) depth_clip_enable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct PreRastKey {
    pub(super) stage0_hash: u64,
    pub(super) stage0_subgroup: Option<u32>,
    pub(super) is_mesh: bool,
    pub(super) gs_hash: Option<u64>,
    pub(super) rasterizer: RasterizerKey,
    pub(super) layout_raw: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct MsKey {
    pub(super) sample_count: u32,
    pub(super) sample_mask: u32,
    pub(super) alpha_to_coverage: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct FragShaderKey {
    pub(super) ps_hash: Option<u64>,
    pub(super) ps_subgroup: Option<u32>,
    pub(super) ms: Option<MsKey>,
    pub(super) layout_raw: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct FragOutputKey {
    pub(super) color_formats: [DxgiFormat; 8],
    pub(super) num_rts: u32,
    pub(super) dsv_format: DxgiFormat,
    pub(super) blend: BlendDesc,
    pub(super) ms: MsKey,
}

#[derive(Default)]
pub(super) struct PipelineStats {
    pub(super) linked_gfx: AtomicU64,
    pub(super) lto_queued: AtomicU64,
    pub(super) lto_swapped: AtomicU64,
    pub(super) lto_failed: AtomicU64,
    pub(super) lto_dropped_full: AtomicU64,
    pub(super) smi_probe_hits: AtomicU64,
    pub(super) smi_probe_misses: AtomicU64,
}

struct ComputeCompileGuard {
    gate: Option<Arc<(Mutex<usize>, Condvar)>>,
}

impl Drop for ComputeCompileGuard {
    fn drop(&mut self) {
        let Some(gate) = &self.gate else {
            return;
        };
        let mut active = gate.0.lock().unwrap_or_else(|e| e.into_inner());
        *active = active.saturating_sub(1);
        gate.1.notify_one();
    }
}

fn bypass_compile_gate() -> bool {
    current_compile_scope() == CompileScope::Foreground
}

fn acquire_compute_compile_slot() -> ComputeCompileGuard {
    if bypass_compile_gate() {
        return ComputeCompileGuard { gate: None };
    }
    static GATE: OnceLock<(Arc<(Mutex<usize>, Condvar)>, usize)> = OnceLock::new();
    let (gate, limit) = GATE.get_or_init(|| {
        let cpus = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4);
        let limit = compile_limit(std::env::var("LARP_VK_COMPUTE_COMPILE_LIMIT").ok().as_deref(), cpus);
        (Arc::new((Mutex::new(0), Condvar::new())), limit)
    });
    let mut active = gate.0.lock().unwrap_or_else(|e| e.into_inner());
    while *active >= *limit {
        active = gate.1.wait(active).unwrap_or_else(|e| e.into_inner());
    }
    *active += 1;
    ComputeCompileGuard { gate: Some(Arc::clone(gate)) }
}

fn acquire_gfx_compile_slot() -> ComputeCompileGuard {
    if bypass_compile_gate() {
        return ComputeCompileGuard { gate: None };
    }
    static GATE: OnceLock<(Arc<(Mutex<usize>, Condvar)>, usize)> = OnceLock::new();
    let (gate, limit) = GATE.get_or_init(|| {
        let cpus = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4);
        let limit = compile_limit(std::env::var("LARP_VK_GFX_COMPILE_LIMIT").ok().as_deref(), cpus);
        (Arc::new((Mutex::new(0), Condvar::new())), limit)
    });
    let mut active = gate.0.lock().unwrap_or_else(|e| e.into_inner());
    while *active >= *limit {
        active = gate.1.wait(active).unwrap_or_else(|e| e.into_inner());
    }
    *active += 1;
    ComputeCompileGuard { gate: Some(Arc::clone(gate)) }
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

pub(super) trait Pinnable {
    fn is_pinned(&self) -> bool;
}

impl<K: Eq + std::hash::Hash + Clone, T: Pinnable> SingleFlightCache<K, Arc<T>> {
    pub(super) fn retain_shared_or_pinned(&self) -> (usize, usize) {
        let mut ready = self.ready.write().unwrap_or_else(|e| e.into_inner());
        let mut evicted: Vec<Arc<T>> = Vec::new();
        ready.retain(|_, v| {
            if !v.is_pinned() && Arc::strong_count(v) == 1 {
                evicted.push(Arc::clone(v));
                false
            } else {
                true
            }
        });
        let remaining = ready.len();
        drop(ready);
        let n = evicted.len();
        drop(evicted);
        (n, remaining)
    }
}

pub(super) struct GplLib {
    pub(super) device: Arc<VkDevice>,
    pub(super) pipeline: vk::Pipeline,
    pub(super) pinned: AtomicBool,
    pub(super) retains_lto: bool,
}

impl GplLib {
    pub(super) fn new(
        device: Arc<VkDevice>,
        pipeline: vk::Pipeline,
        pinned: bool,
        retains_lto: bool,
    ) -> Self {
        Self {
            device,
            pipeline,
            pinned: AtomicBool::new(pinned),
            retains_lto,
        }
    }

    pub(super) fn pin(&self) {
        self.pinned.store(true, Ordering::Release);
    }

    pub(super) fn is_pinned(&self) -> bool {
        self.pinned.load(Ordering::Acquire)
    }
}

impl Pinnable for GplLib {
    fn is_pinned(&self) -> bool {
        GplLib::is_pinned(self)
    }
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
    in_memory_cache: bool,
    cache: Arc<RwLock<Option<Arc<OwnedPipelineCache>>>>,
    private: PrivateCachePool<VkCacheOps>,
    cache_path: Mutex<Option<PathBuf>>,
    cache_load: Arc<CacheLoadLatch>,
    loaded_cache_bytes: Arc<AtomicU64>,
    cache_dirty: AtomicBool,
    flush_lock: Mutex<()>,
    flush_seq: AtomicU64,
    pipelines: Arc<HandleTable<PipelineEntry>>,
    stats: Arc<PipelineStats>,
    lto: lto::LtoWorker,
    retired_lto: Arc<lto::RetiredLtoQueue>,
    smi: smi::SmiCache,
    binary_store: Arc<OnceLock<PipelineBinaryStore>>,
    debug_names: RwLock<FxHashMap<u32, String>>,
    cmd_sigs: HandleTable<CmdSigInfo>,
    compute_libs: SingleFlightCache<ComputePipelineKey, Arc<GplLib>>,
    vi_libs: SingleFlightCache<VertexInputKey, Arc<GplLib>>,
    pre_rast_libs: SingleFlightCache<PreRastKey, Arc<GplLib>>,
    frag_libs: SingleFlightCache<FragShaderKey, Arc<GplLib>>,
    frag_out_libs: SingleFlightCache<FragOutputKey, Arc<GplLib>>,
}

fn mesa_cache_disabled(val: Option<&str>) -> bool {
    val.map(str::trim)
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

// Skip VkPipelineCache when the driver's own disk cache is active: NVIDIA GLCache (lobomfz/PengVIn#1210, Smimo) or Mesa RADV.
pub(super) fn in_memory_cache_policy(
    larp_env: Option<&str>,
    driver_id: vk::DriverId,
    gl_disk_cache: Option<&str>,
    mesa_cache_disable: Option<&str>,
) -> bool {
    match larp_env.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => {
            let nvidia_glcache = driver_id == vk::DriverId::NVIDIA_PROPRIETARY
                && gl_disk_cache.map(str::trim) != Some("0");
            let radv_disk_cache =
                driver_id == vk::DriverId::MESA_RADV && !mesa_cache_disabled(mesa_cache_disable);
            !(nvidia_glcache || radv_disk_cache)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ProbeState {
    Off,
    Active,
    Missed,
}

thread_local! {
    static PROBE: std::cell::Cell<ProbeState> = const { std::cell::Cell::new(ProbeState::Off) };
}

pub(super) fn probe_active() -> bool {
    PROBE.with(|p| p.get() != ProbeState::Off)
}

pub(super) fn probe_missed() -> bool {
    PROBE.with(|p| p.get() == ProbeState::Missed)
}

pub(super) fn note_probe_error(err: &BackendError) {
    if probe_active() && err.is_compile_required() {
        PROBE.with(|p| p.set(ProbeState::Missed));
    }
}

fn apply_probe_flag(f: vk::PipelineCreateFlags, probe: bool) -> vk::PipelineCreateFlags {
    if probe {
        f | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
    } else {
        f
    }
}

#[cfg(test)]
pub(super) fn create_flags_for(descbuf: bool, probe: bool) -> vk::PipelineCreateFlags {
    apply_probe_flag(desc_create_flags_for(descbuf), probe)
}

pub(super) fn should_mark_dirty(in_memory: bool, scope: CompileScope, probing: bool) -> bool {
    in_memory && scope != CompileScope::Prewarm && !probing
}

impl PipelineManager {
    pub fn set_compile_probe(&self, on: bool) -> Option<bool> {
        self.device.instance.pipeline_creation_cache_control.then(|| {
            let next = if on { ProbeState::Active } else { ProbeState::Off };
            PROBE.with(|p| p.replace(next) != ProbeState::Off)
        })
    }

    pub(super) fn create_flags(&self) -> vk::PipelineCreateFlags {
        apply_probe_flag(desc_create_flags(&self.device), probe_active())
    }

    pub(super) fn lib_create_flags(&self, pin: bool) -> vk::PipelineCreateFlags {
        gpl_lib_flags(
            self.device.uses_descriptor_buffer(),
            probe_active(),
            self.device.gpl_lto && pin,
        )
    }

    pub fn lto_record_gen(&self) -> u64 {
        self.retired_lto.current_gen()
    }

    pub fn drain_retired_lto_up_to(&self, safe_gen: u64) -> Vec<vk::Pipeline> {
        self.retired_lto.drain_up_to(safe_gen)
    }

    pub(super) fn log_pipeline_stats(&self, reason: &'static str) {
        let n = |c: &AtomicU64| c.load(Ordering::Relaxed);
        tracing::info!(
            reason,
            vi_libs = self.vi_libs.len(),
            pre_raster_libs = self.pre_rast_libs.len(),
            ps_libs = self.frag_libs.len(),
            frag_out_libs = self.frag_out_libs.len(),
            compute_pipelines = self.compute_libs.len(),
            linked_gfx = n(&self.stats.linked_gfx),
            lto_queued = n(&self.stats.lto_queued),
            lto_swapped = n(&self.stats.lto_swapped),
            lto_failed = n(&self.stats.lto_failed),
            lto_dropped_full = n(&self.stats.lto_dropped_full),
            smi_probe_hits = n(&self.stats.smi_probe_hits),
            smi_probe_misses = n(&self.stats.smi_probe_misses),
            smi_ids = self.smi.len(),
            eds3_enabled = self.device.eds3.any(),
            eds3_depth_clip = self.device.eds3.depth_clip,
            eds3_polygon_mode = self.device.eds3.polygon_mode,
            smi_enabled = self.device.ext_smi.is_some(),
            fast_linking = self.device.gpl_fast_linking,
            gpl_lto = self.device.gpl_lto,
            "Vulkan pipeline stats"
        );
        if let Some(store) = self.binary_store.get() {
            let s = store.stats();
            tracing::info!(
                reason,
                hits = s.hits,
                misses = s.misses,
                stores = s.stores,
                corrupt = s.corrupt,
                fallbacks = s.fallbacks,
                bytes = s.bytes,
                dir = %store.root().display(),
                "Vulkan pipeline binary store stats"
            );
        }
    }

    pub(super) fn mark_dirty(&self) {
        if should_mark_dirty(self.in_memory_cache, current_compile_scope(), probe_active()) {
            self.cache_dirty.store(true, Ordering::Release);
        }
    }
}

impl Drop for PipelineManager {
    fn drop(&mut self) {
        self.lto.shutdown();
        for pipe in self.retired_lto.drain_all() {
            unsafe {
                self.device.raw.destroy_pipeline(pipe, None);
            }
        }
        self.log_pipeline_stats("shutdown");
        self.cache_load.join();
        self.pipeline_cache_flush();
        self.private.destroy_all();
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

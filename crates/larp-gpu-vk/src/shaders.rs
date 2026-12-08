use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use larp_gpu_abi::{
    BackendError, BackendResult, CardComparePassDesc, CardFetchPassDesc, DxgiFormat, ImageId,
    IndirectClampParams, RetilePassDesc, RtInstancesPassDesc, RtTrianglesPassDesc,
};

use super::device::VkDevice;
use super::resource::{ResourceStore, dxgi_to_vk_format, is_depth_dxgi, vk_format_aspect};

mod depth_extract;
mod dispatch;
mod draw;
mod init;
mod pipelines;

pub use depth_extract::{depth_extract_dispatches, staged_depth_extract_fallbacks};
pub(crate) use depth_extract::{
    DepthExtractRegion, depth_extract_eligible, inc_staged_depth_extract_fallbacks,
    is_depth_extract_pair,
};

const SPV_INDIRECT_CLAMP: &[u8] = include_bytes!("shaders/indirect_clamp.comp.spv");
const SPV_CARD_COMPARE: &[u8] = include_bytes!("shaders/card_compare.comp.spv");
const SPV_CARD_FETCH: &[u8] = include_bytes!("shaders/card_fetch.comp.spv");
const SPV_DEPTH_PLANE_VERT: &[u8] = include_bytes!("shaders/depth_plane.vert.spv");
const SPV_DEPTH_PLANE_STEPS: &[u8] = include_bytes!("shaders/depth_plane_steps.frag.spv");
const SPV_DEPTH_PLANE_FLOATS: &[u8] = include_bytes!("shaders/depth_plane_floats.frag.spv");
const SPV_DEPTH_EXTRACT_FRAG: &[u8] = include_bytes!("shaders/depth_extract.frag.spv");
const SPV_PRESENT_PLANE_VERT: &[u8] = include_bytes!("shaders/present_plane.vert.spv");
const SPV_PRESENT_PLANE_FRAG: &[u8] = include_bytes!("shaders/present_plane.frag.spv");
const SPV_NIS_SDR: &[u8] = include_bytes!("shaders/nis_sharpen_sdr.comp.spv");
const SPV_NIS_HDR: &[u8] = include_bytes!("shaders/nis_sharpen_hdr.comp.spv");
const SPV_RT_DECODE_INDICES: &[u8] = include_bytes!("shaders/rt_decode_indices.comp.spv");
const SPV_RT_DECODE_POSITIONS: &[u8] = include_bytes!("shaders/rt_decode_positions.comp.spv");
const SPV_RT_BUILD_INSTANCES: &[u8] = include_bytes!("shaders/rt_build_instances.comp.spv");
const SPV_RT_COPY_TRIANGLES: &[u8] = include_bytes!("shaders/rt_copy_triangles.comp.spv");
const SPV_RT_COPY_POOL: &[u8] = include_bytes!("shaders/rt_copy_pool.comp.spv");
pub(super) const SPV_RETILE: &[u8] = include_bytes!("shaders/retile.comp.spv");

const ENTRY_MAIN: &CStr = c"main";
const RING_SETS: u32 = 4096;
const NIS_BLOCK: u32 = 32;
const RT_MAX_GROUPS: u32 = 65_535;

#[repr(C)]
#[derive(Clone, Copy)]
struct IndirectClampPush {
    src_args_va: u64,
    count_va: u64,
    dst_args_va: u64,
    budget_va: u64,
    kind: u32,
    stride: u32,
    records: u32,
    args_offset: u32,
    has_count: u32,
    count_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CardComparePush {
    now_va: u64,
    hashes_va: u64,
    differs_va: u64,
    first: u32,
    skew: u32,
    size: u32,
    pieces: u32,
    out_at: u32,
    compare: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CardFetchPush {
    now_va: u64,
    differs_va: u64,
    table_va: u64,
    fetched_va: u64,
    first: u32,
    skew: u32,
    size: u32,
    pieces: u32,
    out_at: u32,
    landed: u32,
    slots: u32,
    groups: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PresentPlanePush {
    exposure_mul: f32,
    paper_white_nits: f32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtDecodeIndicesPush {
    src_va: u64,
    dst_va: u64,
    triangles: u32,
    swap: u32,
    bias: u32,
    unused: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtDecodePositionsPush {
    header_va: u64,
    src_va: u64,
    dst_va: u64,
    vertices: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtBuildInstancesPush {
    src_va: u64,
    table_va: u64,
    copies_va: u64,
    out_va: u64,
    misses_va: u64,
    array_va: u64,
    count: u32,
    entries: u32,
    bias: u32,
    unused: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtCopyTrianglesPush {
    vb_va: u64,
    ib_va: u64,
    tf_va: u64,
    out_va: u64,
    triangles: u32,
    first: u32,
    geometry: u32,
    geometries: u32,
    format: u32,
    stride: u32,
    vertices: u32,
    vbias: u32,
    index_size: u32,
    ibias: u32,
    transform: u32,
    tbias: u32,
    threads: u32,
    unused: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtCopyPoolPush {
    pool_va: u64,
    dst_offset: u32,
    src_offset: u32,
    dwords: u32,
    threads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RetilePush {
    src_va: u64,
    dst_va: u64,
    lut_va: u64,
    element_bytes: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
    depth_pitch: u32,
    base: u32,
    slab_bytes: u32,
    pitch_blocks: u32,
    align_log2: u32,
    bl0: u32,
    bl1: u32,
    bl2: u32,
    tail0: u32,
    tail1: u32,
    tail2: u32,
    thick: u32,
    linear: u32,
}

const _: () = assert!(std::mem::size_of::<RetilePush>() == 96);

struct ComputePass {
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

struct DescriptorRing {
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    sets: Vec<vk::DescriptorSet>,
    cursor: AtomicU32,
}

impl DescriptorRing {
    fn next_set(&self) -> vk::DescriptorSet {
        let idx = self.cursor.fetch_add(1, Ordering::Relaxed) as usize % self.sets.len();
        self.sets[idx]
    }
}

pub struct InternalShaders {
    device: Arc<VkDevice>,
    linear_sampler: vk::Sampler,
    indirect_clamp: ComputePass,
    card_compare: ComputePass,
    card_fetch: ComputePass,
    rt_decode_indices: ComputePass,
    rt_decode_positions: ComputePass,
    rt_build_instances: ComputePass,
    rt_copy_triangles: ComputePass,
    rt_copy_pool: ComputePass,
    retile: ComputePass,
    nis_ring: DescriptorRing,
    nis_layout: vk::PipelineLayout,
    nis_sdr: vk::Pipeline,
    nis_hdr: vk::Pipeline,
    present_ring: DescriptorRing,
    present_layout: vk::PipelineLayout,
    present_vert: vk::ShaderModule,
    present_frag: vk::ShaderModule,
    present_pipelines: Mutex<HashMap<(vk::Format, bool), vk::Pipeline>>,
    depth_ring: DescriptorRing,
    depth_layout: vk::PipelineLayout,
    depth_vert: vk::ShaderModule,
    depth_steps_frag: vk::ShaderModule,
    depth_floats_frag: vk::ShaderModule,
    depth_pipelines: Mutex<HashMap<(vk::Format, bool), vk::Pipeline>>,
    extract_ring: DescriptorRing,
    extract_layout: vk::PipelineLayout,
    extract_frag: vk::ShaderModule,
    extract_d32: Option<vk::Pipeline>,
    extract_d32s8: Option<vk::Pipeline>,
}

unsafe impl Send for InternalShaders {}
unsafe impl Sync for InternalShaders {}

fn vk_err(context: &str, err: vk::Result) -> BackendError {
    BackendError::Driver {
        code: i64::from(err.as_raw()),
        message: format!("{context}: {err:?}"),
    }
}

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn as_bytes<T: Copy>(val: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), size_of::<T>()) }
}

fn create_shader_module(raw: &ash::Device, bytes: &[u8]) -> BackendResult<vk::ShaderModule> {
    let words = spv_words(bytes);
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    unsafe { raw.create_shader_module(&info, None) }.map_err(|e| vk_err("create_shader_module", e))
}

fn create_bda_compute_pass(
    device: &VkDevice,
    spv: &[u8],
    push_size: u32,
) -> BackendResult<ComputePass> {
    let raw = &device.raw;
    let module = create_shader_module(raw, spv)?;
    let range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_size);
    let layout_info =
        vk::PipelineLayoutCreateInfo::default().push_constant_ranges(std::slice::from_ref(&range));
    let layout = unsafe { raw.create_pipeline_layout(&layout_info, None) }
        .map_err(|e| vk_err("create_pipeline_layout", e))?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(ENTRY_MAIN);
    // No set layouts, yet descriptor-buffer offsets stay bound at set 0 during dispatch; flag satisfies VUID-vkCmdDispatch-None-08117.
    let desc_flags = if device.uses_descriptor_buffer() {
        vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
    } else {
        vk::PipelineCreateFlags::empty()
    };
    let pipe_info = vk::ComputePipelineCreateInfo::default()
        .flags(desc_flags)
        .stage(stage)
        .layout(layout);
    let result = unsafe {
        raw.create_compute_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&pipe_info),
            None,
        )
    };
    unsafe { raw.destroy_shader_module(module, None) };
    let pipeline = match result {
        Ok(pipes) => pipes[0],
        Err((_, err)) => {
            unsafe { raw.destroy_pipeline_layout(layout, None) };
            return Err(vk_err("create_compute_pipelines", err));
        }
    };
    Ok(ComputePass { layout, pipeline })
}

fn create_descriptor_ring(
    device: &VkDevice,
    bindings: &[vk::DescriptorSetLayoutBinding<'_>],
    pool_sizes: &[vk::DescriptorPoolSize],
) -> BackendResult<DescriptorRing> {
    let raw = &device.raw;
    let mut bind_flag = vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
    if device.has_update_unused_while_pending {
        bind_flag |= vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING;
    }
    let binding_flags = vec![bind_flag; bindings.len()];
    let mut flags_info =
        vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
    let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
        .bindings(bindings)
        .push_next(&mut flags_info);
    let set_layout = unsafe { raw.create_descriptor_set_layout(&layout_info, None) }
        .map_err(|e| vk_err("create_descriptor_set_layout", e))?;
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
        .max_sets(RING_SETS)
        .pool_sizes(pool_sizes);
    let pool = unsafe { raw.create_descriptor_pool(&pool_info, None) }
        .map_err(|e| vk_err("create_descriptor_pool", e))?;
    let layouts = vec![set_layout; RING_SETS as usize];
    let alloc_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    let sets = unsafe { raw.allocate_descriptor_sets(&alloc_info) }
        .map_err(|e| vk_err("allocate_descriptor_sets", e))?;
    Ok(DescriptorRing {
        pool,
        set_layout,
        sets,
        cursor: AtomicU32::new(0),
    })
}

fn create_compute_with_layout(
    raw: &ash::Device,
    spv: &[u8],
    layout: vk::PipelineLayout,
) -> BackendResult<vk::Pipeline> {
    let module = create_shader_module(raw, spv)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(ENTRY_MAIN);
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let result = unsafe {
        raw.create_compute_pipelines(vk::PipelineCache::null(), std::slice::from_ref(&info), None)
    };
    unsafe { raw.destroy_shader_module(module, None) };
    result
        .map(|p| p[0])
        .map_err(|(_, e)| vk_err("create_compute_pipelines", e))
}

impl Drop for InternalShaders {
    fn drop(&mut self) {
        let raw = &self.device.raw;
        unsafe {
            for pass in [
                &self.indirect_clamp,
                &self.card_compare,
                &self.card_fetch,
                &self.rt_decode_indices,
                &self.rt_decode_positions,
                &self.rt_build_instances,
                &self.rt_copy_triangles,
                &self.rt_copy_pool,
                &self.retile,
            ] {
                raw.destroy_pipeline(pass.pipeline, None);
                raw.destroy_pipeline_layout(pass.layout, None);
            }
            raw.destroy_pipeline(self.nis_sdr, None);
            raw.destroy_pipeline(self.nis_hdr, None);
            raw.destroy_pipeline_layout(self.nis_layout, None);
            raw.destroy_descriptor_pool(self.nis_ring.pool, None);
            raw.destroy_descriptor_set_layout(self.nis_ring.set_layout, None);
            if let Ok(mut map) = self.present_pipelines.lock() {
                for (_, pipe) in map.drain() {
                    raw.destroy_pipeline(pipe, None);
                }
            }
            raw.destroy_shader_module(self.present_vert, None);
            raw.destroy_shader_module(self.present_frag, None);
            raw.destroy_pipeline_layout(self.present_layout, None);
            raw.destroy_descriptor_pool(self.present_ring.pool, None);
            raw.destroy_descriptor_set_layout(self.present_ring.set_layout, None);
            if let Ok(mut map) = self.depth_pipelines.lock() {
                for (_, pipe) in map.drain() {
                    raw.destroy_pipeline(pipe, None);
                }
            }
            raw.destroy_shader_module(self.depth_vert, None);
            raw.destroy_shader_module(self.depth_steps_frag, None);
            raw.destroy_shader_module(self.depth_floats_frag, None);
            raw.destroy_pipeline_layout(self.depth_layout, None);
            raw.destroy_descriptor_pool(self.depth_ring.pool, None);
            raw.destroy_descriptor_set_layout(self.depth_ring.set_layout, None);
            for pipe in [self.extract_d32, self.extract_d32s8].into_iter().flatten() {
                raw.destroy_pipeline(pipe, None);
            }
            raw.destroy_shader_module(self.extract_frag, None);
            raw.destroy_pipeline_layout(self.extract_layout, None);
            raw.destroy_descriptor_pool(self.extract_ring.pool, None);
            raw.destroy_descriptor_set_layout(self.extract_ring.set_layout, None);
            raw.destroy_sampler(self.linear_sampler, None);
        }
    }
}

use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use larp_gpu_abi::{
    BackendError, BackendResult, CardComparePassDesc, CardFetchPassDesc, DxgiFormat, ImageId,
    IndirectClampParams, RtInstancesPassDesc, RtTrianglesPassDesc,
};

use super::device::VkDevice;
use super::resource::{ResourceStore, dxgi_to_vk_format, is_depth_dxgi, vk_format_aspect};

const SPV_INDIRECT_CLAMP: &[u8] = include_bytes!("shaders/indirect_clamp.comp.spv");
const SPV_CARD_COMPARE: &[u8] = include_bytes!("shaders/card_compare.comp.spv");
const SPV_CARD_FETCH: &[u8] = include_bytes!("shaders/card_fetch.comp.spv");
const SPV_DEPTH_PLANE_VERT: &[u8] = include_bytes!("shaders/depth_plane.vert.spv");
const SPV_DEPTH_PLANE_STEPS: &[u8] = include_bytes!("shaders/depth_plane_steps.frag.spv");
const SPV_DEPTH_PLANE_FLOATS: &[u8] = include_bytes!("shaders/depth_plane_floats.frag.spv");
const SPV_PRESENT_PLANE_VERT: &[u8] = include_bytes!("shaders/present_plane.vert.spv");
const SPV_PRESENT_PLANE_FRAG: &[u8] = include_bytes!("shaders/present_plane.frag.spv");
const SPV_NIS_SDR: &[u8] = include_bytes!("shaders/nis_sharpen_sdr.comp.spv");
const SPV_NIS_HDR: &[u8] = include_bytes!("shaders/nis_sharpen_hdr.comp.spv");
const SPV_RT_DECODE_INDICES: &[u8] = include_bytes!("shaders/rt_decode_indices.comp.spv");
const SPV_RT_DECODE_POSITIONS: &[u8] = include_bytes!("shaders/rt_decode_positions.comp.spv");
const SPV_RT_BUILD_INSTANCES: &[u8] = include_bytes!("shaders/rt_build_instances.comp.spv");
const SPV_RT_COPY_TRIANGLES: &[u8] = include_bytes!("shaders/rt_copy_triangles.comp.spv");
const SPV_RT_COPY_POOL: &[u8] = include_bytes!("shaders/rt_copy_pool.comp.spv");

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
    raw: &ash::Device,
    spv: &[u8],
    push_size: u32,
) -> BackendResult<ComputePass> {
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
    let pipe_info = vk::ComputePipelineCreateInfo::default()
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

impl InternalShaders {
    pub fn new(device: Arc<VkDevice>) -> BackendResult<Self> {
        let raw = &device.raw;
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(vk::LOD_CLAMP_NONE);
        let linear_sampler = unsafe { raw.create_sampler(&sampler_info, None) }
            .map_err(|e| vk_err("create_sampler", e))?;

        let indirect_clamp = create_bda_compute_pass(
            raw,
            SPV_INDIRECT_CLAMP,
            size_of::<IndirectClampPush>() as u32,
        )?;
        let card_compare =
            create_bda_compute_pass(raw, SPV_CARD_COMPARE, size_of::<CardComparePush>() as u32)?;
        let card_fetch =
            create_bda_compute_pass(raw, SPV_CARD_FETCH, size_of::<CardFetchPush>() as u32)?;
        let rt_decode_indices = create_bda_compute_pass(
            raw,
            SPV_RT_DECODE_INDICES,
            size_of::<RtDecodeIndicesPush>() as u32,
        )?;
        let rt_decode_positions = create_bda_compute_pass(
            raw,
            SPV_RT_DECODE_POSITIONS,
            size_of::<RtDecodePositionsPush>() as u32,
        )?;
        let rt_build_instances = create_bda_compute_pass(
            raw,
            SPV_RT_BUILD_INSTANCES,
            size_of::<RtBuildInstancesPush>() as u32,
        )?;
        let rt_copy_triangles = create_bda_compute_pass(
            raw,
            SPV_RT_COPY_TRIANGLES,
            size_of::<RtCopyTrianglesPush>() as u32,
        )?;
        let rt_copy_pool =
            create_bda_compute_pass(raw, SPV_RT_COPY_POOL, size_of::<RtCopyPoolPush>() as u32)?;

        let nis_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let nis_pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(RING_SETS),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(RING_SETS),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(RING_SETS),
        ];
        let nis_ring = create_descriptor_ring(&device, &nis_bindings, &nis_pool_sizes)?;
        let nis_push = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(112);
        let nis_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&nis_ring.set_layout))
            .push_constant_ranges(std::slice::from_ref(&nis_push));
        let nis_layout = unsafe { raw.create_pipeline_layout(&nis_layout_info, None) }
            .map_err(|e| vk_err("create_nis_layout", e))?;
        let nis_sdr = create_compute_with_layout(raw, SPV_NIS_SDR, nis_layout)?;
        let nis_hdr = create_compute_with_layout(raw, SPV_NIS_HDR, nis_layout)?;

        let present_bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let present_pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(RING_SETS)];
        let present_ring = create_descriptor_ring(&device, &present_bindings, &present_pool_sizes)?;
        let present_push = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(size_of::<PresentPlanePush>() as u32);
        let present_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&present_ring.set_layout))
            .push_constant_ranges(std::slice::from_ref(&present_push));
        let present_layout = unsafe { raw.create_pipeline_layout(&present_layout_info, None) }
            .map_err(|e| vk_err("create_present_layout", e))?;
        let present_vert = create_shader_module(raw, SPV_PRESENT_PLANE_VERT)?;
        let present_frag = create_shader_module(raw, SPV_PRESENT_PLANE_FRAG)?;

        let depth_bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let depth_pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(RING_SETS)];
        let depth_ring = create_descriptor_ring(&device, &depth_bindings, &depth_pool_sizes)?;
        let depth_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&depth_ring.set_layout));
        let depth_layout = unsafe { raw.create_pipeline_layout(&depth_layout_info, None) }
            .map_err(|e| vk_err("create_depth_layout", e))?;
        let depth_vert = create_shader_module(raw, SPV_DEPTH_PLANE_VERT)?;
        let depth_steps_frag = create_shader_module(raw, SPV_DEPTH_PLANE_STEPS)?;
        let depth_floats_frag = create_shader_module(raw, SPV_DEPTH_PLANE_FLOATS)?;

        Ok(Self {
            device,
            linear_sampler,
            indirect_clamp,
            card_compare,
            card_fetch,
            rt_decode_indices,
            rt_decode_positions,
            rt_build_instances,
            rt_copy_triangles,
            rt_copy_pool,
            nis_ring,
            nis_layout,
            nis_sdr,
            nis_hdr,
            present_ring,
            present_layout,
            present_vert,
            present_frag,
            present_pipelines: Mutex::new(HashMap::new()),
            depth_ring,
            depth_layout,
            depth_vert,
            depth_steps_frag,
            depth_floats_frag,
            depth_pipelines: Mutex::new(HashMap::new()),
        })
    }

    pub fn dispatch_indirect_clamp(
        &self,
        cmd: vk::CommandBuffer,
        params: &IndirectClampParams,
        src_args_va: u64,
        count_va: u64,
        dst_args_va: u64,
        budget_va: u64,
    ) {
        if params.records == 0 && (params.has_count & 8) == 0 {
            return;
        }
        let push = IndirectClampPush {
            src_args_va,
            count_va,
            dst_args_va,
            budget_va,
            kind: params.kind,
            stride: params.stride,
            records: params.records,
            args_offset: params.args_offset,
            has_count: params.has_count,
            count_offset: params.count_offset,
        };
        let groups = params.records.max(1).div_ceil(64);
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.indirect_clamp.pipeline,
            );
            raw.cmd_push_constants(
                cmd,
                self.indirect_clamp.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
        }
    }

    pub fn dispatch_card_compare(&self, cmd: vk::CommandBuffer, desc: &CardComparePassDesc) {
        if desc.pieces == 0 {
            return;
        }
        let push = CardComparePush {
            now_va: desc.now_va,
            hashes_va: desc.hashes_va,
            differs_va: desc.differs_va,
            first: desc.first,
            skew: desc.skew,
            size: desc.size,
            pieces: desc.pieces,
            out_at: desc.out_at,
            compare: desc.compare,
        };
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.card_compare.pipeline,
            );
            raw.cmd_push_constants(
                cmd,
                self.card_compare.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, desc.pieces, 1, 1);
        }
    }

    pub fn dispatch_card_fetch(&self, cmd: vk::CommandBuffer, desc: &CardFetchPassDesc) {
        if desc.pieces == 0 || desc.groups == 0 {
            return;
        }
        let push = CardFetchPush {
            now_va: desc.now_va,
            differs_va: desc.differs_va,
            table_va: desc.table_va,
            fetched_va: desc.fetched_va,
            first: desc.first,
            skew: desc.skew,
            size: desc.size,
            pieces: desc.pieces,
            out_at: desc.out_at,
            landed: desc.landed,
            slots: desc.slots,
            groups: desc.groups,
        };
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.card_fetch.pipeline,
            );
            raw.cmd_push_constants(
                cmd,
                self.card_fetch.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, desc.groups, 1, 1);
        }
    }

    pub fn draw_depth_plane(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ResourceStore,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
    ) {
        self.draw_depth_plane_sub(
            cmd,
            resources,
            twin,
            depth,
            depth_format,
            sixteen_bit_steps,
            0,
            u32::MAX,
            0,
            u32::MAX,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_depth_plane_sub(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ResourceStore,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
        first_mip: u32,
        mip_count: u32,
        first_slice: u32,
        slice_count: u32,
    ) {
        static DEPTH_PLANE_CALLS: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        static DEPTH_PLANE_ERRORS: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let call_num = DEPTH_PLANE_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        let vk_depth_fmt = dxgi_to_vk_format(depth_format, true);
        let pipeline = match self.get_depth_pipeline(vk_depth_fmt, sixteen_bit_steps) {
            Ok(p) => p,
            Err(e) => {
                let errs = DEPTH_PLANE_ERRORS.fetch_add(1, Ordering::Relaxed) + 1;
                tracing::warn!(call_num, errs, ?vk_depth_fmt, sixteen_bit_steps, error = %e, "draw_depth_plane: pipeline creation failed");
                return;
            }
        };
        let Some(twin_entry) = resources.get_image(twin) else {
            let errs = DEPTH_PLANE_ERRORS.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::warn!(call_num, errs, ?twin, "draw_depth_plane: missing twin image");
            return;
        };
        let Some(depth_entry) = resources.get_image(depth) else {
            let errs = DEPTH_PLANE_ERRORS.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::warn!(call_num, errs, ?depth, "draw_depth_plane: missing depth image");
            return;
        };
        let twin_fmt = if sixteen_bit_steps {
            vk::Format::R16_UINT
        } else {
            vk::Format::R32_SFLOAT
        };
        let depth_aspect = vk_format_aspect(vk_depth_fmt);
        let has_stencil = depth_aspect.contains(vk::ImageAspectFlags::STENCIL);
        let layers = depth_entry.array_layers.max(1);
        let mips = depth_entry.mip_levels.max(1);
        let mip_end = first_mip.saturating_add(mip_count).min(mips);
        let slice_end = first_slice.saturating_add(slice_count).min(layers);
        if first_mip >= mip_end || first_slice >= slice_end {
            return;
        }
        let raw = &self.device.raw;
        let pre_barriers = [
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(twin_entry.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: twin_entry.aspect,
                    base_mip_level: 0,
                    level_count: twin_entry.mip_levels.max(1),
                    base_array_layer: 0,
                    layer_count: twin_entry.array_layers.max(1),
                }),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .dst_access_mask(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(depth_entry.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: depth_entry.aspect,
                    base_mip_level: first_mip,
                    level_count: mip_end - first_mip,
                    base_array_layer: first_slice,
                    layer_count: slice_end - first_slice,
                }),
        ];
        let pre_dep = vk::DependencyInfo::default().image_memory_barriers(&pre_barriers);
        unsafe { raw.cmd_pipeline_barrier2(cmd, &pre_dep) };
        let mut drew_any = false;
        for slice in first_slice..slice_end {
            for mip in first_mip..mip_end {
                let twin_view = match resources.get_or_create_image_view(
                    twin,
                    vk::ImageViewType::TYPE_2D_ARRAY,
                    twin_fmt,
                    vk::ImageAspectFlags::COLOR,
                    mip,
                    1,
                    slice,
                    1,
                    vk::ComponentMapping::default(),
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        let errs = DEPTH_PLANE_ERRORS.fetch_add(1, Ordering::Relaxed) + 1;
                        tracing::warn!(call_num, errs, ?twin, ?twin_fmt, mip, slice, error = %e, "draw_depth_plane: twin view creation failed");
                        continue;
                    }
                };
                let depth_view = match resources.get_or_create_image_view(
                    depth,
                    vk::ImageViewType::TYPE_2D,
                    vk_depth_fmt,
                    depth_aspect,
                    mip,
                    1,
                    slice,
                    1,
                    vk::ComponentMapping::default(),
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        let errs = DEPTH_PLANE_ERRORS.fetch_add(1, Ordering::Relaxed) + 1;
                        tracing::warn!(call_num, errs, ?depth, ?vk_depth_fmt, mip, slice, error = %e, "draw_depth_plane: depth view creation failed");
                        continue;
                    }
                };
                let extent = vk::Extent2D {
                    width: ((depth_entry.desc.width as u32) >> mip).max(1),
                    height: (depth_entry.desc.height >> mip).max(1),
                };
                let set = self.depth_ring.next_set();
                let img_info = vk::DescriptorImageInfo::default()
                    .image_view(twin_view)
                    .image_layout(vk::ImageLayout::GENERAL);
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&img_info));
                let depth_att = vk::RenderingAttachmentInfo::default()
                    .image_view(depth_view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE);
                let mut render_info = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent,
                    })
                    .layer_count(1)
                    .depth_attachment(&depth_att);
                if has_stencil {
                    render_info = render_info.stencil_attachment(&depth_att);
                }
                let vp = vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: extent.width as f32,
                    height: extent.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                let scissor = vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                };
                unsafe {
                    raw.update_descriptor_sets(std::slice::from_ref(&write), &[]);
                    raw.cmd_begin_rendering(cmd, &render_info);
                    raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                    raw.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.depth_layout,
                        0,
                        std::slice::from_ref(&set),
                        &[],
                    );
                    raw.cmd_set_viewport(cmd, 0, std::slice::from_ref(&vp));
                    raw.cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor));
                    raw.cmd_draw(cmd, 3, 1, 0, 0);
                    raw.cmd_end_rendering(cmd);
                }
                drew_any = true;
            }
        }
        if drew_any {
            let post_barrier = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::ALL_COMMANDS,
                )
                .dst_access_mask(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                        | vk::AccessFlags2::MEMORY_READ
                        | vk::AccessFlags2::MEMORY_WRITE,
                )
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(depth_entry.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: depth_entry.aspect,
                    base_mip_level: first_mip,
                    level_count: mip_end - first_mip,
                    base_array_layer: first_slice,
                    layer_count: slice_end - first_slice,
                });
            let post_dep =
                vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&post_barrier));
            unsafe { raw.cmd_pipeline_barrier2(cmd, &post_dep) };
        }
        if call_num == 1 {
            tracing::info!(?twin, ?depth, ?vk_depth_fmt, sixteen_bit_steps, drew_any, "draw_depth_plane: first invocation");
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_present_plane(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ResourceStore,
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
        let vk_back_fmt = resources
            .get_image(back)
            .map(|e| e.vk_format)
            .unwrap_or_else(|| dxgi_to_vk_format(back_format, is_depth_dxgi(back_format)));
        let Ok(pipeline) = self.get_present_pipeline(vk_back_fmt, blend) else {
            return;
        };
        let vk_src_fmt = dxgi_to_vk_format(src_format, is_depth_dxgi(src_format));
        let Ok(src_view) = resources.get_or_create_image_view(
            src,
            vk::ImageViewType::TYPE_2D,
            vk_src_fmt,
            vk::ImageAspectFlags::COLOR,
            0,
            1,
            0,
            1,
            vk::ComponentMapping::default(),
        ) else {
            return;
        };
        let Ok(back_view) = resources.get_or_create_image_view(
            back,
            vk::ImageViewType::TYPE_2D,
            vk_back_fmt,
            vk::ImageAspectFlags::COLOR,
            0,
            1,
            0,
            1,
            vk::ComponentMapping::default(),
        ) else {
            return;
        };
        let set = self.present_ring.next_set();
        let img_info = vk::DescriptorImageInfo::default()
            .sampler(self.linear_sampler)
            .image_view(src_view)
            .image_layout(vk::ImageLayout::GENERAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&img_info));
        let (max_w, max_h) = resources
            .get_image(back)
            .map(|e| ((e.desc.width as u32).max(1), e.desc.height.max(1)))
            .unwrap_or((back_size[0].max(1), back_size[1].max(1)));
        let extent = vk::Extent2D {
            width: back_size[0].max(1).min(max_w),
            height: back_size[1].max(1).min(max_h),
        };
        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(back_view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let render_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_att));
        let vp = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        };
        let push = PresentPlanePush {
            exposure_mul,
            paper_white_nits,
            flags,
        };
        let raw = &self.device.raw;
        unsafe {
            raw.update_descriptor_sets(std::slice::from_ref(&write), &[]);
            raw.cmd_begin_rendering(cmd, &render_info);
            raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            raw.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.present_layout,
                0,
                std::slice::from_ref(&set),
                &[],
            );
            raw.cmd_push_constants(
                cmd,
                self.present_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                as_bytes(&push),
            );
            raw.cmd_set_viewport(cmd, 0, std::slice::from_ref(&vp));
            raw.cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor));
            raw.cmd_draw(cmd, 3, 1, 0, 0);
            raw.cmd_end_rendering(cmd);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_nis_sharpen(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ResourceStore,
        src: ImageId,
        dst: ImageId,
        format: DxgiFormat,
        config_words: &[u32; 28],
        width: u32,
        height: u32,
        hdr: bool,
    ) -> BackendResult<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let vk_fmt = dxgi_to_vk_format(format, is_depth_dxgi(format));
        let src_view = resources.get_or_create_image_view(
            src,
            vk::ImageViewType::TYPE_2D,
            vk_fmt,
            vk::ImageAspectFlags::COLOR,
            0,
            1,
            0,
            1,
            vk::ComponentMapping::default(),
        )?;
        let dst_view = resources.get_or_create_image_view(
            dst,
            vk::ImageViewType::TYPE_2D,
            vk_fmt,
            vk::ImageAspectFlags::COLOR,
            0,
            1,
            0,
            1,
            vk::ComponentMapping::default(),
        )?;
        let set = self.nis_ring.next_set();
        let samp_info = vk::DescriptorImageInfo::default().sampler(self.linear_sampler);
        let src_info = vk::DescriptorImageInfo::default()
            .image_view(src_view)
            .image_layout(vk::ImageLayout::GENERAL);
        let dst_info = vk::DescriptorImageInfo::default()
            .image_view(dst_view)
            .image_layout(vk::ImageLayout::GENERAL);
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&samp_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&src_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&dst_info)),
        ];
        let pipeline = if hdr { self.nis_hdr } else { self.nis_sdr };
        let raw = &self.device.raw;
        unsafe {
            raw.update_descriptor_sets(&writes, &[]);
            raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            raw.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.nis_layout,
                0,
                std::slice::from_ref(&set),
                &[],
            );
            raw.cmd_push_constants(
                cmd,
                self.nis_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(config_words),
            );
            raw.cmd_dispatch(
                cmd,
                width.div_ceil(NIS_BLOCK),
                height.div_ceil(NIS_BLOCK),
                1,
            );
        }
        Ok(())
    }

    pub fn dispatch_rt_decode_indices(
        &self,
        cmd: vk::CommandBuffer,
        triangles: u32,
        swap: bool,
        bias: u32,
        src_va: u64,
        dst_va: u64,
    ) {
        if triangles == 0 {
            return;
        }
        let push = RtDecodeIndicesPush {
            src_va,
            dst_va,
            triangles,
            swap: u32::from(swap),
            bias,
            unused: 0,
        };
        let pairs = triangles.div_ceil(2);
        let groups = pairs.div_ceil(64);
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.rt_decode_indices.pipeline,
            );
            raw.cmd_push_constants(
                cmd,
                self.rt_decode_indices.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
        }
    }

    pub fn dispatch_rt_decode_positions(
        &self,
        cmd: vk::CommandBuffer,
        vertices: u32,
        stride: u32,
        header_va: u64,
        src_va: u64,
        dst_va: u64,
    ) {
        if vertices == 0 {
            return;
        }
        let push = RtDecodePositionsPush {
            header_va,
            src_va,
            dst_va,
            vertices,
            stride,
        };
        let groups = vertices.div_ceil(64);
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.rt_decode_positions.pipeline,
            );
            raw.cmd_push_constants(
                cmd,
                self.rt_decode_positions.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
        }
    }

    pub fn dispatch_rt_build_instances(
        &self,
        cmd: vk::CommandBuffer,
        params: &RtInstancesPassDesc,
    ) {
        if params.count == 0 {
            return;
        }
        let push = RtBuildInstancesPush {
            src_va: params.src_va,
            table_va: params.table_va,
            copies_va: params.copies_va,
            out_va: params.out_va,
            misses_va: params.misses_va,
            array_va: params.array_va,
            count: params.count,
            entries: params.entries,
            bias: params.bias,
            unused: 0,
        };
        let groups = params.count.div_ceil(64);
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.rt_build_instances.pipeline,
            );
            raw.cmd_push_constants(
                cmd,
                self.rt_build_instances.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
        }
    }

    pub fn dispatch_rt_copy_triangles(&self, cmd: vk::CommandBuffer, params: &RtTrianglesPassDesc) {
        if params.triangles == 0 && params.geometries == 0 {
            return;
        }
        let groups = if params.threads > 0 {
            params.threads.div_ceil(64).clamp(1, RT_MAX_GROUPS)
        } else {
            params.triangles.max(1).div_ceil(64).clamp(1, RT_MAX_GROUPS)
        };
        let push = RtCopyTrianglesPush {
            vb_va: params.vb_va,
            ib_va: params.ib_va,
            tf_va: params.tf_va,
            out_va: params.out_va,
            triangles: params.triangles,
            first: params.first,
            geometry: params.geometry,
            geometries: params.geometries,
            format: params.format,
            stride: params.stride,
            vertices: params.vertices,
            vbias: params.vbias,
            index_size: params.index_size,
            ibias: params.ibias,
            transform: params.transform,
            tbias: params.tbias,
            threads: groups * 64,
            unused: 0,
        };
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.rt_copy_triangles.pipeline,
            );
            raw.cmd_push_constants(
                cmd,
                self.rt_copy_triangles.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
        }
    }

    pub fn dispatch_rt_copy_pool(
        &self,
        cmd: vk::CommandBuffer,
        dst_offset: u32,
        src_offset: u32,
        dwords: u32,
        pool_va: u64,
    ) {
        if dwords == 0 {
            return;
        }
        let groups = dwords.div_ceil(64).clamp(1, RT_MAX_GROUPS);
        let push = RtCopyPoolPush {
            pool_va,
            dst_offset,
            src_offset,
            dwords,
            threads: groups * 64,
        };
        let raw = &self.device.raw;
        unsafe {
            raw.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.rt_copy_pool.pipeline,
            );
            raw.cmd_push_constants(
                cmd,
                self.rt_copy_pool.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
        }
    }

    fn get_present_pipeline(&self, format: vk::Format, blend: bool) -> BackendResult<vk::Pipeline> {
        let mut cache = self
            .present_pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(&pipe) = cache.get(&(format, blend)) {
            return Ok(pipe);
        }
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(self.present_vert)
                .name(ENTRY_MAIN),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(self.present_frag)
                .name(ENTRY_MAIN),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_att = vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(blend)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        let cb = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(std::slice::from_ref(&blend_att));
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(std::slice::from_ref(&format));
        let info = vk::GraphicsPipelineCreateInfo::default()
            .push_next(&mut rendering)
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cb)
            .dynamic_state(&ds)
            .layout(self.present_layout);
        let pipe = unsafe {
            self.device.raw.create_graphics_pipelines(
                vk::PipelineCache::null(),
                std::slice::from_ref(&info),
                None,
            )
        }
        .map_err(|(_, e)| vk_err("create_present_pipeline", e))?[0];
        cache.insert((format, blend), pipe);
        Ok(pipe)
    }

    fn get_depth_pipeline(
        &self,
        depth_format: vk::Format,
        sixteen_bit_steps: bool,
    ) -> BackendResult<vk::Pipeline> {
        let mut cache = self
            .depth_pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(&pipe) = cache.get(&(depth_format, sixteen_bit_steps)) {
            return Ok(pipe);
        }
        let frag = if sixteen_bit_steps {
            self.depth_steps_frag
        } else {
            self.depth_floats_frag
        };
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(self.depth_vert)
                .name(ENTRY_MAIN),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag)
                .name(ENTRY_MAIN),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let dss = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::ALWAYS);
        let cb = vk::PipelineColorBlendStateCreateInfo::default();
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let has_stencil = vk_format_aspect(depth_format).contains(vk::ImageAspectFlags::STENCIL);
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .depth_attachment_format(depth_format)
            .stencil_attachment_format(if has_stencil {
                depth_format
            } else {
                vk::Format::UNDEFINED
            });
        let info = vk::GraphicsPipelineCreateInfo::default()
            .push_next(&mut rendering)
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&dss)
            .color_blend_state(&cb)
            .dynamic_state(&ds)
            .layout(self.depth_layout);
        let pipe = unsafe {
            self.device.raw.create_graphics_pipelines(
                vk::PipelineCache::null(),
                std::slice::from_ref(&info),
                None,
            )
        }
        .map_err(|(_, e)| vk_err("create_depth_pipeline", e))?[0];
        cache.insert((depth_format, sixteen_bit_steps), pipe);
        Ok(pipe)
    }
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
            raw.destroy_sampler(self.linear_sampler, None);
        }
    }
}

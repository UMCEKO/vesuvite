use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use ash::vk;
use ash::vk::Handle as _;
use larp_gpu_abi::{
    BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE,
    BIND_STORAGE_TEXEL, BIND_TLAS, BIND_UNIFORM_TEXEL, BackendError, BackendResult, BufferId,
    BufferSrvDesc, BufferUavDesc, CbvDesc, ComponentMapping, DescHeapHandle, DescHeapInfo,
    DescHeapKind, DxgiFormat, ImageId, ImageSrvDesc, ImageUavDesc, MAX_SAMPLER_SLOTS,
    MAX_VIEW_SLOTS_PORTABLE, MemoryKind, MemoryPool, PUSH_CONSTANTS_SIZE, ResourceDesc,
    SampleDesc, SamplerDesc, StaticSamplerDesc,
};

use super::device::VkDevice;
use super::resource::{ResourceStore, dxgi_to_vk_format, is_depth_dxgi, vk_format_aspect};

#[derive(Clone, Copy, Debug)]
pub struct StaticSamplerSet {
    pub layout: vk::DescriptorSetLayout,
    pub set: vk::DescriptorSet,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct SamplerKey {
    filter: u32,
    address_u: u32,
    address_v: u32,
    address_w: u32,
    mip_lod_bias: u32,
    max_anisotropy: u32,
    comparison_func: u32,
    border_color: [u32; 4],
    min_lod: u32,
    max_lod: u32,
}

impl SamplerKey {
    fn from_desc(desc: &SamplerDesc) -> Self {
        let canon = |f: f32| if f == 0.0 { 0u32 } else { f.to_bits() };
        Self {
            filter: desc.filter,
            address_u: desc.address_u,
            address_v: desc.address_v,
            address_w: desc.address_w,
            mip_lod_bias: canon(desc.mip_lod_bias),
            max_anisotropy: desc.max_anisotropy,
            comparison_func: desc.comparison_func,
            border_color: [
                canon(desc.border_color[0]),
                canon(desc.border_color[1]),
                canon(desc.border_color[2]),
                canon(desc.border_color[3]),
            ],
            min_lod: canon(desc.min_lod),
            max_lod: canon(desc.max_lod),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct SlotMask(u8);

impl SlotMask {
    const EMPTY: Self = Self(0);
    const SAMPLED_IMAGE: Self = Self(1 << 0);
    const STORAGE_IMAGE: Self = Self(1 << 1);
    const STORAGE_BUFFER: Self = Self(1 << 2);
    const UNIFORM_TEXEL: Self = Self(1 << 3);
    const STORAGE_TEXEL: Self = Self(1 << 4);
    const TLAS: Self = Self(1 << 5);
    const SAMPLER: Self = Self(1 << 6);

    const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl std::ops::BitOr for SlotMask {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for SlotMask {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

struct DescHeapEntry {
    kind: DescHeapKind,
    count: u32,
    slots: RwLock<Vec<SlotMask>>,
}

const NULL_BUFFER_SIZE: u64 = 256;

struct NullResources {
    buffer_id: BufferId,
    buffer: vk::Buffer,
    buffer_view: vk::BufferView,
    image_id: ImageId,
    image_view: vk::ImageView,
}

pub struct DescriptorManager {
    device: Arc<VkDevice>,
    resources: Arc<ResourceStore>,
    null_res: NullResources,
    set0_layout: vk::DescriptorSetLayout,
    set0_pool: vk::DescriptorPool,
    set0_set: vk::DescriptorSet,
    set0_lock: Mutex<()>,
    empty_set_layout: vk::DescriptorSetLayout,
    view_slots: u32,
    tlas_slots: u32,
    sampler_slots: u32,
    warn_budget: AtomicU32,
    samplers: RwLock<HashMap<SamplerKey, vk::Sampler>>,
    static_sampler_sets: RwLock<HashMap<Vec<(u32, SamplerKey)>, StaticSamplerSet>>,
    static_sampler_pools: Mutex<Vec<vk::DescriptorPool>>,
    pipeline_layouts: RwLock<HashMap<(u64, u64), vk::PipelineLayout>>,
    heaps: RwLock<HashMap<DescHeapHandle, Arc<DescHeapEntry>>>,
    next_heap_id: AtomicU32,
    tlas_by_va: RwLock<HashMap<u64, vk::AccelerationStructureKHR>>,
}

impl DescriptorManager {
    pub fn new(device: Arc<VkDevice>, resources: Arc<ResourceStore>) -> BackendResult<Self> {
        let view_slots = if device.caps.view_heap_limit > 0 {
            device.caps.view_heap_limit
        } else {
            MAX_VIEW_SLOTS_PORTABLE
        };

        let mut bind_flags =
            vk::DescriptorBindingFlags::UPDATE_AFTER_BIND | vk::DescriptorBindingFlags::PARTIALLY_BOUND;
        if device.has_update_unused_while_pending {
            bind_flags |= vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING;
        }

        let sampler_slots = if device.max_sampler_descriptors > 0 {
            MAX_SAMPLER_SLOTS.min(device.max_sampler_descriptors)
        } else {
            MAX_SAMPLER_SLOTS
        };
        let tlas_type = if device.has_ray_query {
            vk::DescriptorType::ACCELERATION_STRUCTURE_KHR
        } else {
            vk::DescriptorType::STORAGE_BUFFER
        };
        let tlas_count = if device.has_ray_query {
            view_slots.min(device.max_accel_descriptors.max(1))
        } else {
            1
        };
        let tlas_flags = if device.has_ray_query && !device.has_accel_update_after_bind {
            bind_flags & !vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
        } else {
            bind_flags
        };

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_SAMPLED_IMAGE)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_STORAGE_IMAGE)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_STORAGE_BUFFER)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_UNIFORM_TEXEL)
                .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_SAMPLER_HEAP)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(sampler_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_TLAS)
                .descriptor_type(tlas_type)
                .descriptor_count(tlas_count)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_STORAGE_TEXEL)
                .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
        ];
        let binding_flags = [
            bind_flags, bind_flags, bind_flags, bind_flags, bind_flags, tlas_flags, bind_flags,
        ];
        let mut flags_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(&bindings)
            .push_next(&mut flags_info);

        let set0_layout = unsafe {
            device
                .raw
                .create_descriptor_set_layout(&layout_info, None)
                .map_err(|e| vk_err("create set0 descriptor set layout", e))?
        };

        let mut pool_sizes = vec![
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(view_slots),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(view_slots),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(view_slots + if device.has_ray_query { 0 } else { 1 }),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                .descriptor_count(view_slots),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(sampler_slots),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                .descriptor_count(view_slots),
        ];
        if device.has_ray_query {
            pool_sizes.push(
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(tlas_count),
            );
        }

        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        let set0_pool = unsafe {
            device
                .raw
                .create_descriptor_pool(&pool_info, None)
                .map_err(|e| {
                    device.raw.destroy_descriptor_set_layout(set0_layout, None);
                    vk_err("create set0 descriptor pool", e)
                })?
        };

        let layouts = [set0_layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(set0_pool)
            .set_layouts(&layouts);
        let set0_set = unsafe {
            device
                .raw
                .allocate_descriptor_sets(&alloc_info)
                .map_err(|e| {
                    device.raw.destroy_descriptor_pool(set0_pool, None);
                    device.raw.destroy_descriptor_set_layout(set0_layout, None);
                    vk_err("allocate set0 descriptor set", e)
                })?[0]
        };

        let empty_info = vk::DescriptorSetLayoutCreateInfo::default();
        let empty_set_layout = unsafe {
            device
                .raw
                .create_descriptor_set_layout(&empty_info, None)
                .map_err(|e| {
                    device.raw.destroy_descriptor_pool(set0_pool, None);
                    device.raw.destroy_descriptor_set_layout(set0_layout, None);
                    vk_err("create empty descriptor set layout", e)
                })?
        };

        let null_res = match create_null_resources(&resources) {
            Ok(res) => res,
            Err(err) => {
                unsafe {
                    device.raw.destroy_descriptor_set_layout(empty_set_layout, None);
                    device.raw.destroy_descriptor_pool(set0_pool, None);
                    device.raw.destroy_descriptor_set_layout(set0_layout, None);
                }
                return Err(err);
            }
        };

        let mgr = Self {
            device,
            resources,
            null_res,
            set0_layout,
            set0_pool,
            set0_set,
            set0_lock: Mutex::new(()),
            empty_set_layout,
            view_slots,
            tlas_slots: tlas_count,
            sampler_slots,
            warn_budget: AtomicU32::new(16),
            samplers: RwLock::new(HashMap::new()),
            static_sampler_sets: RwLock::new(HashMap::new()),
            static_sampler_pools: Mutex::new(Vec::new()),
            pipeline_layouts: RwLock::new(HashMap::new()),
            heaps: RwLock::new(HashMap::new()),
            next_heap_id: AtomicU32::new(1),
            tlas_by_va: RwLock::new(HashMap::new()),
        };

        // Pre-populate all sampler heap slots with a linear-clamp fallback matching host.rs.
        let fallback_desc = SamplerDesc {
            filter: 0x15,
            address_u: 3,
            address_v: 3,
            address_w: 3,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: [0.0; 4],
            min_lod: 0.0,
            max_lod: f32::MAX,
        };
        let fallback_sampler = mgr.get_or_create_sampler(&fallback_desc)?;
        let img_infos = vec![
            vk::DescriptorImageInfo::default().sampler(fallback_sampler);
            sampler_slots as usize
        ];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(mgr.set0_set)
            .dst_binding(BIND_SAMPLER_HEAP)
            .dst_array_element(0)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(&img_infos);
        mgr.update_set0(&[write], &[]);

        mgr.write_all_null_views(0);
        if view_slots > 1 {
            mgr.write_all_null_views(view_slots - 1);
        }
        if mgr.device.has_ray_query
            && mgr.device.has_robustness2
            && tlas_count > 1
            && tlas_count != view_slots
        {
            let accels = [vk::AccelerationStructureKHR::null()];
            let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                .acceleration_structures(&accels);
            let tlas_write = vk::WriteDescriptorSet::default()
                .dst_set(mgr.set0_set)
                .dst_binding(BIND_TLAS)
                .dst_array_element(tlas_count - 1)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .push_next(&mut as_write);
            mgr.update_set0(&[tlas_write], &[]);
        }

        Ok(mgr)
    }

    fn update_set0(
        &self,
        writes: &[vk::WriteDescriptorSet<'_>],
        copies: &[vk::CopyDescriptorSet<'_>],
    ) {
        let _guard = self.set0_lock.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            self.device.raw.update_descriptor_sets(writes, copies);
        }
    }

    fn warn_limited(&self, msg: impl std::fmt::Display) {
        if self
            .warn_budget
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .is_ok()
        {
            tracing::warn!(target: "larp_gpu_vk::descriptors", "{msg}");
        }
    }

    pub fn set0_layout(&self) -> vk::DescriptorSetLayout {
        self.set0_layout
    }

    pub fn set0_descriptor_set(&self) -> vk::DescriptorSet {
        self.set0_set
    }

    pub fn get_or_create_sampler(&self, desc: &SamplerDesc) -> BackendResult<vk::Sampler> {
        let key = SamplerKey::from_desc(desc);
        {
            let cache = self.samplers.read().unwrap();
            if let Some(&sampler) = cache.get(&key) {
                return Ok(sampler);
            }
        }

        let (mag, min, mip, aniso, compare_enable, reduction) = decode_d3d12_filter(desc.filter);
        let (raw_border_color, wants_custom_border) = classify_border_color(desc.border_color);
        let custom_border = wants_custom_border && self.device.has_custom_border;
        let border_color = if wants_custom_border && !custom_border {
            fallback_standard_border_color(desc.border_color)
        } else {
            raw_border_color
        };
        let max_bias = self.device.max_sampler_lod_bias.abs();
        let mip_lod_bias = if desc.mip_lod_bias.is_finite() {
            desc.mip_lod_bias.clamp(-max_bias, max_bias)
        } else {
            0.0
        };

        let mut reduction_info =
            vk::SamplerReductionModeCreateInfo::default().reduction_mode(reduction);
        let mut custom_border_info = vk::SamplerCustomBorderColorCreateInfoEXT::default()
            .custom_border_color(vk::ClearColorValue {
                float32: desc.border_color,
            })
            .format(vk::Format::UNDEFINED);

        let mut info = vk::SamplerCreateInfo::default()
            .mag_filter(mag)
            .min_filter(min)
            .mipmap_mode(mip)
            .address_mode_u(d3d12_address_mode(desc.address_u))
            .address_mode_v(d3d12_address_mode(desc.address_v))
            .address_mode_w(d3d12_address_mode(desc.address_w))
            .mip_lod_bias(mip_lod_bias)
            .anisotropy_enable(self.device.has_sampler_anisotropy && aniso && desc.max_anisotropy > 1)
            .max_anisotropy(desc.max_anisotropy.clamp(1, 16) as f32)
            .compare_enable(compare_enable)
            .compare_op(d3d12_compare_op(desc.comparison_func))
            .min_lod(desc.min_lod)
            .max_lod(desc.max_lod.max(desc.min_lod))
            .border_color(border_color);

        if self.device.has_sampler_filter_minmax
            && reduction != vk::SamplerReductionMode::WEIGHTED_AVERAGE
        {
            info = info.push_next(&mut reduction_info);
        }
        if custom_border {
            info = info.push_next(&mut custom_border_info);
        }

        let created = unsafe {
            self.device
                .raw
                .create_sampler(&info, None)
                .map_err(|e| vk_err("create sampler", e))?
        };

        let mut cache = self.samplers.write().unwrap();
        if let Some(&existing) = cache.get(&key) {
            unsafe {
                self.device.raw.destroy_sampler(created, None);
            }
            return Ok(existing);
        }
        cache.insert(key, created);
        Ok(created)
    }

    pub fn get_or_create_static_sampler_set(
        &self,
        samplers: &[StaticSamplerDesc],
    ) -> BackendResult<StaticSamplerSet> {
        let mut key = Vec::with_capacity(samplers.len());
        let already_ordered = samplers
            .windows(2)
            .all(|w| w[0].shader_register < w[1].shader_register);
        if already_ordered {
            for s in samplers {
                key.push((s.shader_register, SamplerKey::from_desc(&static_to_sampler_desc(s))));
            }
        } else {
            let mut ordered: Vec<&StaticSamplerDesc> = samplers.iter().collect();
            ordered.sort_by_key(|s| s.shader_register);
            ordered.dedup_by_key(|s| s.shader_register);
            for s in ordered {
                key.push((s.shader_register, SamplerKey::from_desc(&static_to_sampler_desc(s))));
            }
        }

        {
            let cache = self.static_sampler_sets.read().unwrap();
            if let Some(&existing) = cache.get(&key) {
                return Ok(existing);
            }
        }

        let mut resolved = Vec::with_capacity(key.len());
        if already_ordered {
            for s in samplers {
                let vk_sampler = self.get_or_create_sampler(&static_to_sampler_desc(s))?;
                resolved.push((s.shader_register, vk_sampler));
            }
        } else {
            let mut ordered: Vec<&StaticSamplerDesc> = samplers.iter().collect();
            ordered.sort_by_key(|s| s.shader_register);
            ordered.dedup_by_key(|s| s.shader_register);
            for s in ordered {
                let vk_sampler = self.get_or_create_sampler(&static_to_sampler_desc(s))?;
                resolved.push((s.shader_register, vk_sampler));
            }
        }

        let mut cache = self.static_sampler_sets.write().unwrap();
        if let Some(&existing) = cache.get(&key) {
            return Ok(existing);
        }

        let sampler_handles: Vec<[vk::Sampler; 1]> = resolved.iter().map(|&(_, s)| [s]).collect();
        let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = resolved
            .iter()
            .enumerate()
            .map(|(i, &(reg, _))| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(reg)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .stage_flags(vk::ShaderStageFlags::ALL)
                    .immutable_samplers(&sampler_handles[i])
            })
            .collect();

        let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let layout = unsafe {
            self.device
                .raw
                .create_descriptor_set_layout(&layout_info, None)
                .map_err(|e| vk_err("create static sampler set layout", e))?
        };

        let set = match self.alloc_static_sampler_set(layout) {
            Ok(s) => s,
            Err(err) => {
                unsafe {
                    self.device.raw.destroy_descriptor_set_layout(layout, None);
                }
                return Err(err);
            }
        };

        let result = StaticSamplerSet { layout, set };
        cache.insert(key, result);
        Ok(result)
    }

    pub fn create_pipeline_layout(
        &self,
        stage0_samplers: &[StaticSamplerDesc],
        ps_samplers: &[StaticSamplerDesc],
    ) -> BackendResult<(
        vk::PipelineLayout,
        Option<vk::DescriptorSet>,
        Option<vk::DescriptorSet>,
    )> {
        let s1 = if stage0_samplers.is_empty() {
            None
        } else {
            Some(self.get_or_create_static_sampler_set(stage0_samplers)?)
        };
        let s2 = if ps_samplers.is_empty() {
            None
        } else {
            Some(self.get_or_create_static_sampler_set(ps_samplers)?)
        };

        let l1 = s1.map_or(self.empty_set_layout, |s| s.layout);
        let l2 = s2.map_or(self.empty_set_layout, |s| s.layout);
        let layout = self.get_or_create_pipeline_layout_raw(l1, l2)?;
        Ok((layout, s1.map(|s| s.set), s2.map(|s| s.set)))
    }

    pub fn create_pre_rast_pipeline_layout(
        &self,
        stage0_samplers: &[StaticSamplerDesc],
    ) -> BackendResult<vk::PipelineLayout> {
        let l1 = if stage0_samplers.is_empty() {
            self.empty_set_layout
        } else {
            self.get_or_create_static_sampler_set(stage0_samplers)?.layout
        };
        self.get_or_create_pipeline_layout_raw(l1, vk::DescriptorSetLayout::null())
    }

    pub fn create_frag_pipeline_layout(
        &self,
        ps_samplers: &[StaticSamplerDesc],
    ) -> BackendResult<vk::PipelineLayout> {
        let l2 = if ps_samplers.is_empty() {
            self.empty_set_layout
        } else {
            self.get_or_create_static_sampler_set(ps_samplers)?.layout
        };
        self.get_or_create_pipeline_layout_raw(vk::DescriptorSetLayout::null(), l2)
    }

    fn get_or_create_pipeline_layout_raw(
        &self,
        l1: vk::DescriptorSetLayout,
        l2: vk::DescriptorSetLayout,
    ) -> BackendResult<vk::PipelineLayout> {
        let key = (l1.as_raw(), l2.as_raw());
        {
            let cache = self.pipeline_layouts.read().unwrap();
            if let Some(&layout) = cache.get(&key) {
                return Ok(layout);
            }
        }

        let set_layouts = [self.set0_layout, l1, l2];
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::ALL)
            .offset(0)
            .size(PUSH_CONSTANTS_SIZE)];
        let flags = if self.device.has_gpl {
            vk::PipelineLayoutCreateFlags::INDEPENDENT_SETS_EXT
        } else {
            vk::PipelineLayoutCreateFlags::empty()
        };
        let info = vk::PipelineLayoutCreateInfo::default()
            .flags(flags)
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);

        let created = unsafe {
            self.device
                .raw
                .create_pipeline_layout(&info, None)
                .map_err(|e| vk_err("create pipeline layout", e))?
        };

        let mut cache = self.pipeline_layouts.write().unwrap();
        let layout = if let Some(&existing) = cache.get(&key) {
            unsafe {
                self.device.raw.destroy_pipeline_layout(created, None);
            }
            existing
        } else {
            cache.insert(key, created);
            created
        };
        Ok(layout)
    }

    pub fn create_descriptor_heap(
        &self,
        kind: DescHeapKind,
        count: u32,
    ) -> BackendResult<(DescHeapHandle, DescHeapInfo)> {
        let clamped = match kind {
            DescHeapKind::View => count.min(self.view_slots),
            DescHeapKind::Sampler => count.min(self.sampler_slots),
        };
        let idx = self.next_heap_id.fetch_add(1, Ordering::Relaxed);
        let handle = DescHeapHandle::from_parts(idx, 1);
        let entry = Arc::new(DescHeapEntry {
            kind,
            count: clamped,
            slots: RwLock::new(vec![SlotMask::EMPTY; clamped as usize]),
        });
        self.heaps.write().unwrap().insert(handle, entry);
        let info = DescHeapInfo {
            gpu_base: handle.raw(),
            descriptor_stride: 32,
            count: clamped,
            kind,
        };
        Ok((handle, info))
    }

    pub fn destroy_descriptor_heap(&self, heap: DescHeapHandle) {
        self.heaps.write().unwrap().remove(&heap);
    }

    pub fn register_tlas_handle(&self, gpu_va: u64, accel: vk::AccelerationStructureKHR) {
        if gpu_va != 0 {
            self.tlas_by_va.write().unwrap().insert(gpu_va, accel);
        }
    }

    pub fn unregister_tlas_handle(&self, gpu_va: u64, accel: vk::AccelerationStructureKHR) {
        let mut map = self.tlas_by_va.write().unwrap();
        if map.get(&gpu_va) == Some(&accel) {
            map.remove(&gpu_va);
        }
    }

    pub fn write_cbv(&self, heap: DescHeapHandle, slot: u32, desc: &CbvDesc) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_cbv slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }
        if desc.buffer_location == 0 || desc.size_in_bytes == 0 {
            self.write_null_buffer(heap, slot);
            return;
        }
        let resolved = self
            .resources
            .resolve_buffer_va(desc.buffer_location)
            .map(|(buffer, offset, max_range)| {
                let (aligned_offset, range) = resolve_cbv_range(
                    offset,
                    max_range,
                    desc.size_in_bytes,
                    self.device.min_storage_buffer_offset_alignment,
                );
                (buffer, aligned_offset, range)
            });
        if let Some((buffer, offset, range)) = resolved {
            let info = [vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(offset)
                .range(if range == 0 { vk::WHOLE_SIZE } else { range })];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(self.set0_set)
                .dst_binding(BIND_STORAGE_BUFFER)
                .dst_array_element(slot)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info);
            self.update_set0(&[write], &[]);
            self.record_slot(heap, slot, SlotMask::STORAGE_BUFFER);
        } else {
            self.write_null_buffer(heap, slot);
        }
    }

    pub fn write_srv_buffer(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferSrvDesc,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_srv_buffer slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }

        let Some(entry) = self.resources.get_buffer(buffer) else {
            self.write_null_buffer(heap, slot);
            return;
        };

        let is_raw = (desc.flags & 1) != 0;
        let is_typed =
            !is_raw && desc.structure_byte_stride == 0 && desc.format != DxgiFormat::UNKNOWN;
        if is_typed {
            let vk_fmt = dxgi_to_vk_format(desc.format, false);
            let bpe = dxgi_format_bytes(desc.format).max(1) as u64;
            let offset = if desc.byte_offset != 0 {
                desc.byte_offset
            } else {
                desc.first_element.saturating_mul(bpe)
            };
            if offset >= entry.desc.width {
                self.write_null_srv(heap, slot, 1, desc.format);
                return;
            }
            let avail = entry.desc.width.saturating_sub(offset);
            let range = if desc.num_elements == 0 {
                vk::WHOLE_SIZE
            } else {
                (desc.num_elements as u64).saturating_mul(bpe).min(avail)
            };
            if range == 0 {
                self.write_null_srv(heap, slot, 1, desc.format);
                return;
            }
            match self
                .resources
                .get_or_create_buffer_view(buffer, vk_fmt, offset, range)
            {
                Ok(view) => {
                    let views = [view];
                    let align = self.device.min_storage_buffer_offset_alignment.max(1);
                    let aligned_offset = (offset / align) * align;
                    let delta = offset - aligned_offset;
                    let buf_avail = entry.desc.width.saturating_sub(aligned_offset);
                    let raw_buf_range = if desc.num_elements == 0 {
                        vk::WHOLE_SIZE
                    } else {
                        (desc.num_elements as u64)
                            .saturating_mul(bpe)
                            .saturating_add(delta)
                            .min(buf_avail)
                    };
                    let buf_range = clamp_storage_buffer_range(
                        raw_buf_range,
                        buf_avail,
                        self.device.max_storage_buffer_range,
                    );
                    let buf_info = [vk::DescriptorBufferInfo::default()
                        .buffer(entry.buffer)
                        .offset(aligned_offset)
                        .range(buf_range)];
                    let mut writes = Vec::with_capacity(2);
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.set0_set)
                            .dst_binding(BIND_UNIFORM_TEXEL)
                            .dst_array_element(slot)
                            .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                            .texel_buffer_view(&views),
                    );
                    let mut mask = SlotMask::UNIFORM_TEXEL;
                    if buf_avail > 0 && buf_range != 0 {
                        writes.push(
                            vk::WriteDescriptorSet::default()
                                .dst_set(self.set0_set)
                                .dst_binding(BIND_STORAGE_BUFFER)
                                .dst_array_element(slot)
                                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                .buffer_info(&buf_info),
                        );
                        mask |= SlotMask::STORAGE_BUFFER;
                    }
                    self.update_set0(&writes, &[]);
                    self.record_slot(heap, slot, mask);
                }
                Err(e) => {
                    self.warn_limited(format_args!(
                        "write_srv_buffer view failed slot={slot} fmt={vk_fmt:?}: {e}"
                    ));
                }
            }
            return;
        }

        let elem_size = if desc.structure_byte_stride > 0 {
            desc.structure_byte_stride as u64
        } else if is_raw {
            4
        } else {
            dxgi_format_bytes(desc.format).max(4) as u64
        };
        let offset = if desc.byte_offset != 0 {
            desc.byte_offset
        } else {
            desc.first_element.saturating_mul(elem_size)
        };
        let clamped_offset = offset.min(entry.desc.width);
        let align = self.device.min_storage_buffer_offset_alignment.max(1);
        let aligned_offset = (clamped_offset / align) * align;
        let delta = clamped_offset - aligned_offset;
        let avail = entry.desc.width.saturating_sub(aligned_offset);
        let range = if desc.num_elements == 0 {
            vk::WHOLE_SIZE
        } else {
            (desc.num_elements as u64)
                .saturating_mul(elem_size)
                .saturating_add(delta)
                .min(avail)
        };
        if range == 0 || avail == 0 {
            self.write_null_buffer(heap, slot);
            return;
        }
        let buf_range =
            clamp_storage_buffer_range(range, avail, self.device.max_storage_buffer_range);
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(entry.buffer)
            .offset(aligned_offset)
            .range(buf_range)];
        let texel_align = self.device.min_texel_buffer_offset_alignment.max(1);
        let texel_view = if avail >= 4 && aligned_offset % texel_align == 0 {
            let raw_bytes = if range == vk::WHOLE_SIZE { avail } else { range };
            let max_texel_bytes = u64::from(self.device.max_texel_buffer_elements).saturating_mul(4);
            let clamped_bytes = if max_texel_bytes > 0 {
                raw_bytes.min(max_texel_bytes)
            } else {
                raw_bytes
            };
            let texel_bytes = clamped_bytes & !3u64;
            if texel_bytes >= 4 {
                self.resources
                    .get_or_create_buffer_view(
                        buffer,
                        vk::Format::R32_UINT,
                        aligned_offset,
                        texel_bytes,
                    )
                    .ok()
            } else {
                None
            }
        } else {
            None
        };
        let texel_views = texel_view.map(|v| [v]);
        let mut writes = Vec::with_capacity(2);
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(self.set0_set)
                .dst_binding(BIND_STORAGE_BUFFER)
                .dst_array_element(slot)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info),
        );
        let mut mask = SlotMask::STORAGE_BUFFER;
        if let Some(ref views) = texel_views {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set0_set)
                    .dst_binding(BIND_UNIFORM_TEXEL)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                    .texel_buffer_view(views),
            );
            mask |= SlotMask::UNIFORM_TEXEL;
        }
        self.update_set0(&writes, &[]);
        self.record_slot(heap, slot, mask);
    }

    pub fn write_srv_image(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        image: ImageId,
        desc: &ImageSrvDesc,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_srv_image slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }
        let Some(entry) = self.resources.get_image(image) else {
            self.write_null_srv(heap, slot, desc.dimension, desc.format);
            return;
        };

        let is_depth_img = entry
            .aspect
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
        let eff_dxgi = if desc.format == DxgiFormat::UNKNOWN {
            entry.desc.format
        } else {
            desc.format
        };
        let mut vk_fmt = if desc.format == DxgiFormat::UNKNOWN || is_depth_img {
            entry.vk_format
        } else {
            dxgi_to_vk_format(desc.format, false)
        };
        let view_type = srv_dimension_to_vk(desc.dimension);
        let aspect = resolve_image_aspect(entry.aspect, vk_fmt, desc.format, desc.plane_slice);
        let mip_count = if desc.mip_levels == 0 || desc.mip_levels == u32::MAX {
            vk::REMAINING_MIP_LEVELS
        } else {
            desc.mip_levels
        };
        let base_layer = if view_type == vk::ImageViewType::TYPE_3D {
            0
        } else {
            desc.first_array_slice
        };
        let layer_count = resolve_srv_layer_count(
            view_type,
            base_layer,
            desc.array_size,
            entry.desc.depth_or_array_size as u32,
        );
        let mut swizzle = decode_component_mapping(desc.component_mapping, aspect);
        if (vk_fmt == vk::Format::A8_UNORM_KHR || eff_dxgi == DxgiFormat::A8_UNORM)
            && !self.device.has_maintenance5
        {
            vk_fmt = vk::Format::R8_UNORM;
            swizzle = vk::ComponentMapping {
                r: vk::ComponentSwizzle::ZERO,
                g: vk::ComponentSwizzle::ZERO,
                b: vk::ComponentSwizzle::ZERO,
                a: vk::ComponentSwizzle::R,
            };
        }
        if matches!(eff_dxgi.0, 88 | 92 | 93) {
            swizzle.a = vk::ComponentSwizzle::ONE;
        }
        let srv_layout = vk::ImageLayout::GENERAL;

        match self.resources.get_or_create_image_view_with_usage(
            image,
            view_type,
            vk_fmt,
            aspect,
            desc.most_detailed_mip,
            mip_count,
            base_layer,
            layer_count,
            swizzle,
            vk::ImageUsageFlags::SAMPLED,
        ) {
            Ok(view) => {
                let info = [vk::DescriptorImageInfo::default()
                    .image_view(view)
                    .image_layout(srv_layout)];
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(self.set0_set)
                    .dst_binding(BIND_SAMPLED_IMAGE)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&info);
                self.update_set0(&[write], &[]);
                self.record_slot(heap, slot, SlotMask::SAMPLED_IMAGE);
            }
            Err(e) => {
                self.warn_limited(format_args!(
                    "write_srv_image view failed slot={slot} fmt={vk_fmt:?} view_type={view_type:?}: {e}"
                ));
            }
        }
    }

    pub fn write_srv_accel_struct(&self, heap: DescHeapHandle, slot: u32, tlas_gpu_va: u64) {
        if !self.device.has_ray_query {
            return;
        }
        if slot >= self.tlas_slots {
            self.warn_limited(format_args!(
                "write_srv_accel_struct slot {slot} >= tlas_slots {}",
                self.tlas_slots
            ));
            return;
        }
        let accel = self
            .tlas_by_va
            .read()
            .unwrap()
            .get(&tlas_gpu_va)
            .copied()
            .unwrap_or(vk::AccelerationStructureKHR::null());
        if accel == vk::AccelerationStructureKHR::null() && !self.device.has_robustness2 {
            self.record_slot(heap, slot, SlotMask::EMPTY);
            return;
        }
        let accels = [accel];
        let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(&accels);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set0_set)
            .dst_binding(BIND_TLAS)
            .dst_array_element(slot)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .push_next(&mut as_write);
        self.update_set0(&[write], &[]);
        self.record_slot(heap, slot, SlotMask::TLAS);
    }

    pub fn write_uav_buffer(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferUavDesc,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_uav_buffer slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }

        let Some(entry) = self.resources.get_buffer(buffer) else {
            self.write_null_buffer(heap, slot);
            return;
        };

        let is_raw = (desc.flags & 1) != 0;
        let is_typed =
            !is_raw && desc.structure_byte_stride == 0 && desc.format != DxgiFormat::UNKNOWN;
        if is_typed {
            let vk_fmt = dxgi_to_vk_format(desc.format, false);
            let bpe = dxgi_format_bytes(desc.format).max(1) as u64;
            let offset = desc.first_element.saturating_mul(bpe);
            if offset >= entry.desc.width {
                self.write_null_uav(heap, slot, 1, desc.format);
                return;
            }
            let avail = entry.desc.width.saturating_sub(offset);
            let range = if desc.num_elements == 0 {
                vk::WHOLE_SIZE
            } else {
                (desc.num_elements as u64).saturating_mul(bpe).min(avail)
            };
            if range == 0 {
                self.write_null_uav(heap, slot, 1, desc.format);
                return;
            }
            match self
                .resources
                .get_or_create_buffer_view(buffer, vk_fmt, offset, range)
            {
                Ok(view) => {
                    let views = [view];
                    let align = self.device.min_storage_buffer_offset_alignment.max(1);
                    let aligned_offset = (offset / align) * align;
                    let delta = offset - aligned_offset;
                    let buf_avail = entry.desc.width.saturating_sub(aligned_offset);
                    let raw_buf_range = if desc.num_elements == 0 {
                        vk::WHOLE_SIZE
                    } else {
                        (desc.num_elements as u64)
                            .saturating_mul(bpe)
                            .saturating_add(delta)
                            .min(buf_avail)
                    };
                    let buf_range = clamp_storage_buffer_range(
                        raw_buf_range,
                        buf_avail,
                        self.device.max_storage_buffer_range,
                    );
                    let buf_info = [vk::DescriptorBufferInfo::default()
                        .buffer(entry.buffer)
                        .offset(aligned_offset)
                        .range(buf_range)];
                    let mut writes = Vec::with_capacity(3);
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.set0_set)
                            .dst_binding(BIND_STORAGE_TEXEL)
                            .dst_array_element(slot)
                            .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                            .texel_buffer_view(&views),
                    );
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.set0_set)
                            .dst_binding(BIND_UNIFORM_TEXEL)
                            .dst_array_element(slot)
                            .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                            .texel_buffer_view(&views),
                    );
                    let mut mask = SlotMask::STORAGE_TEXEL | SlotMask::UNIFORM_TEXEL;
                    if buf_avail > 0 && buf_range != 0 {
                        writes.push(
                            vk::WriteDescriptorSet::default()
                                .dst_set(self.set0_set)
                                .dst_binding(BIND_STORAGE_BUFFER)
                                .dst_array_element(slot)
                                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                .buffer_info(&buf_info),
                        );
                        mask |= SlotMask::STORAGE_BUFFER;
                    }
                    self.update_set0(&writes, &[]);
                    self.record_slot(heap, slot, mask);
                }
                Err(e) => {
                    self.warn_limited(format_args!(
                        "write_uav_buffer view failed slot={slot} fmt={vk_fmt:?}: {e}"
                    ));
                }
            }
            return;
        }

        let elem_size = if desc.structure_byte_stride > 0 {
            desc.structure_byte_stride as u64
        } else if is_raw {
            4
        } else {
            dxgi_format_bytes(desc.format).max(4) as u64
        };
        let clamped_offset = desc
            .first_element
            .saturating_mul(elem_size)
            .min(entry.desc.width);
        let align = self.device.min_storage_buffer_offset_alignment.max(1);
        let aligned_offset = (clamped_offset / align) * align;
        let delta = clamped_offset - aligned_offset;
        let avail = entry.desc.width.saturating_sub(aligned_offset);
        let range = if desc.num_elements == 0 {
            vk::WHOLE_SIZE
        } else {
            (desc.num_elements as u64)
                .saturating_mul(elem_size)
                .saturating_add(delta)
                .min(avail)
        };
        if range == 0 || avail == 0 {
            self.write_null_buffer(heap, slot);
            return;
        }
        let buf_range =
            clamp_storage_buffer_range(range, avail, self.device.max_storage_buffer_range);
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(entry.buffer)
            .offset(aligned_offset)
            .range(buf_range)];
        let texel_align = self.device.min_texel_buffer_offset_alignment.max(1);
        let texel_view = if avail >= 4 && aligned_offset % texel_align == 0 {
            let raw_bytes = if range == vk::WHOLE_SIZE { avail } else { range };
            let max_texel_bytes = u64::from(self.device.max_texel_buffer_elements).saturating_mul(4);
            let clamped_bytes = if max_texel_bytes > 0 {
                raw_bytes.min(max_texel_bytes)
            } else {
                raw_bytes
            };
            let texel_bytes = clamped_bytes & !3u64;
            if texel_bytes >= 4 {
                self.resources
                    .get_or_create_buffer_view(
                        buffer,
                        vk::Format::R32_UINT,
                        aligned_offset,
                        texel_bytes,
                    )
                    .ok()
            } else {
                None
            }
        } else {
            None
        };
        let texel_views = texel_view.map(|v| [v]);
        let mut writes = Vec::with_capacity(3);
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(self.set0_set)
                .dst_binding(BIND_STORAGE_BUFFER)
                .dst_array_element(slot)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info),
        );
        let mut mask = SlotMask::STORAGE_BUFFER;
        if let Some(ref views) = texel_views {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set0_set)
                    .dst_binding(BIND_STORAGE_TEXEL)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                    .texel_buffer_view(views),
            );
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set0_set)
                    .dst_binding(BIND_UNIFORM_TEXEL)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                    .texel_buffer_view(views),
            );
            mask |= SlotMask::STORAGE_TEXEL | SlotMask::UNIFORM_TEXEL;
        }
        self.update_set0(&writes, &[]);
        self.record_slot(heap, slot, mask);
    }

    pub fn write_uav_image(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        image: ImageId,
        desc: &ImageUavDesc,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_uav_image slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }
        let Some(entry) = self.resources.get_image(image) else {
            self.write_null_uav(heap, slot, desc.dimension, desc.format);
            return;
        };

        let vk_fmt = if desc.format == DxgiFormat::UNKNOWN {
            entry.vk_format
        } else {
            dxgi_to_vk_format(
                desc.format,
                entry.aspect.contains(vk::ImageAspectFlags::DEPTH),
            )
        };
        let (view_type, base_layer, layer_count) = resolve_uav_view_layers(
            uav_dimension_to_vk(desc.dimension),
            desc.first_array_slice,
            desc.array_size,
        );
        let aspect = resolve_image_aspect(entry.aspect, vk_fmt, desc.format, desc.plane_slice);

        match self.resources.get_or_create_image_view_with_usage(
            image,
            view_type,
            vk_fmt,
            aspect,
            desc.mip_slice,
            1,
            base_layer,
            layer_count,
            vk::ComponentMapping::default(),
            vk::ImageUsageFlags::STORAGE,
        ) {
            Ok(view) => {
                let storage_info = [vk::DescriptorImageInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::GENERAL)];
                let sampled_info = if entry.usage.contains(vk::ImageUsageFlags::SAMPLED) {
                    self.resources
                        .get_or_create_image_view_with_usage(
                            image,
                            view_type,
                            vk_fmt,
                            aspect,
                            desc.mip_slice,
                            1,
                            base_layer,
                            layer_count,
                            vk::ComponentMapping::default(),
                            vk::ImageUsageFlags::SAMPLED,
                        )
                        .ok()
                        .map(|sv| {
                            [vk::DescriptorImageInfo::default()
                                .image_view(sv)
                                .image_layout(vk::ImageLayout::GENERAL)]
                        })
                } else {
                    None
                };
                let mut writes = Vec::with_capacity(2);
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.set0_set)
                        .dst_binding(BIND_STORAGE_IMAGE)
                        .dst_array_element(slot)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&storage_info),
                );
                let mut mask = SlotMask::STORAGE_IMAGE;
                if let Some(ref s_info) = sampled_info {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.set0_set)
                            .dst_binding(BIND_SAMPLED_IMAGE)
                            .dst_array_element(slot)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(s_info),
                    );
                    mask |= SlotMask::SAMPLED_IMAGE;
                }
                self.update_set0(&writes, &[]);
                self.record_slot(heap, slot, mask);
            }
            Err(e) => {
                self.warn_limited(format_args!(
                    "write_uav_image view failed slot={slot} fmt={vk_fmt:?} view_type={view_type:?}: {e}"
                ));
            }
        }
    }

    pub fn write_null_srv(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        dimension: u32,
        format: DxgiFormat,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_null_srv slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }
        self.write_all_null_views(slot);
        let mask = match dimension {
            1 if format != DxgiFormat::UNKNOWN => {
                SlotMask::UNIFORM_TEXEL | SlotMask::STORAGE_BUFFER
            }
            1 => SlotMask::STORAGE_BUFFER | SlotMask::UNIFORM_TEXEL,
            11 if self.device.has_ray_query
                && self.device.has_robustness2
                && slot < self.tlas_slots =>
            {
                SlotMask::TLAS
            }
            11 => SlotMask::EMPTY,
            _ => SlotMask::SAMPLED_IMAGE,
        };
        self.record_slot(heap, slot, mask);
    }

    pub fn write_null_uav(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        dimension: u32,
        format: DxgiFormat,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_null_uav slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }
        self.write_all_null_views(slot);
        let mask = match dimension {
            1 if format != DxgiFormat::UNKNOWN => {
                SlotMask::STORAGE_TEXEL | SlotMask::UNIFORM_TEXEL | SlotMask::STORAGE_BUFFER
            }
            1 => SlotMask::STORAGE_BUFFER | SlotMask::STORAGE_TEXEL | SlotMask::UNIFORM_TEXEL,
            _ => SlotMask::STORAGE_IMAGE | SlotMask::SAMPLED_IMAGE,
        };
        self.record_slot(heap, slot, mask);
    }

    pub fn write_sampler(&self, heap: DescHeapHandle, slot: u32, desc: &SamplerDesc) {
        if slot >= self.sampler_slots {
            self.warn_limited(format_args!(
                "write_sampler slot {slot} >= sampler_slots {}",
                self.sampler_slots
            ));
            return;
        }
        let Ok(sampler) = self.get_or_create_sampler(desc) else {
            return;
        };
        let info = [vk::DescriptorImageInfo::default().sampler(sampler)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set0_set)
            .dst_binding(BIND_SAMPLER_HEAP)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(&info);
        self.update_set0(&[write], &[]);
        self.record_slot(heap, slot, SlotMask::SAMPLER);
    }

    pub fn copy_descriptors_simple(
        &self,
        dst_heap: DescHeapHandle,
        dst_slot: u32,
        src_heap: DescHeapHandle,
        src_slot: u32,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        let (src_entry, dst_entry) = {
            let heaps = self.heaps.read().unwrap();
            let Some(s) = heaps.get(&src_heap).cloned() else {
                return;
            };
            let Some(d) = heaps.get(&dst_heap).cloned() else {
                return;
            };
            (s, d)
        };
        if src_entry.kind != dst_entry.kind {
            return;
        }
        let max_count = count
            .min(src_entry.count.saturating_sub(src_slot))
            .min(dst_entry.count.saturating_sub(dst_slot));
        if max_count == 0 {
            return;
        }

        let src_masks: Vec<SlotMask> = {
            let slots = src_entry.slots.read().unwrap();
            slots[src_slot as usize..(src_slot + max_count) as usize].to_vec()
        };

        const BINDING_BITS: [(SlotMask, u32); 7] = [
            (SlotMask::SAMPLED_IMAGE, BIND_SAMPLED_IMAGE),
            (SlotMask::STORAGE_IMAGE, BIND_STORAGE_IMAGE),
            (SlotMask::STORAGE_BUFFER, BIND_STORAGE_BUFFER),
            (SlotMask::UNIFORM_TEXEL, BIND_UNIFORM_TEXEL),
            (SlotMask::STORAGE_TEXEL, BIND_STORAGE_TEXEL),
            (SlotMask::TLAS, BIND_TLAS),
            (SlotMask::SAMPLER, BIND_SAMPLER_HEAP),
        ];

        let mut copies = Vec::with_capacity(max_count as usize);
        let reverse = dst_slot > src_slot;
        for step in 0..max_count as usize {
            let i = if reverse {
                max_count as usize - 1 - step
            } else {
                step
            };
            let mask = src_masks[i];
            if mask.is_empty() {
                continue;
            }
            let s_idx = src_slot + i as u32;
            let d_idx = dst_slot + i as u32;
            if s_idx == d_idx {
                continue;
            }
            for (bit, binding) in BINDING_BITS {
                if !mask.contains(bit) {
                    continue;
                }
                if bit == SlotMask::TLAS
                    && (s_idx >= self.tlas_slots || d_idx >= self.tlas_slots)
                {
                    continue;
                }
                copies.push(
                    vk::CopyDescriptorSet::default()
                        .src_set(self.set0_set)
                        .src_binding(binding)
                        .src_array_element(s_idx)
                        .dst_set(self.set0_set)
                        .dst_binding(binding)
                        .dst_array_element(d_idx)
                        .descriptor_count(1),
                );
            }
        }

        if !copies.is_empty() {
            self.update_set0(&[], &copies);
        }

        let mut dst_slots = dst_entry.slots.write().unwrap();
        for (i, mask) in src_masks.into_iter().enumerate() {
            dst_slots[dst_slot as usize + i] = mask;
        }
    }

    fn write_all_null_views(&self, slot: u32) {
        let img_info = [vk::DescriptorImageInfo::default()
            .image_view(self.null_res.image_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let buf_info = [vk::DescriptorBufferInfo::default()
            .buffer(self.null_res.buffer)
            .offset(0)
            .range(NULL_BUFFER_SIZE)];
        let texel_views = [self.null_res.buffer_view];
        let accels = [vk::AccelerationStructureKHR::null()];
        let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(&accels);
        let mut writes = Vec::with_capacity(6);
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(self.set0_set)
                .dst_binding(BIND_SAMPLED_IMAGE)
                .dst_array_element(slot)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&img_info),
        );
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(self.set0_set)
                .dst_binding(BIND_STORAGE_IMAGE)
                .dst_array_element(slot)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&img_info),
        );
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(self.set0_set)
                .dst_binding(BIND_STORAGE_BUFFER)
                .dst_array_element(slot)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_info),
        );
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(self.set0_set)
                .dst_binding(BIND_UNIFORM_TEXEL)
                .dst_array_element(slot)
                .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                .texel_buffer_view(&texel_views),
        );
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(self.set0_set)
                .dst_binding(BIND_STORAGE_TEXEL)
                .dst_array_element(slot)
                .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                .texel_buffer_view(&texel_views),
        );
        if self.device.has_ray_query && self.device.has_robustness2 && slot < self.tlas_slots {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set0_set)
                    .dst_binding(BIND_TLAS)
                    .dst_array_element(slot)
                    .descriptor_count(1)
                    .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .push_next(&mut as_write),
            );
        } else if !self.device.has_ray_query && slot == 0 {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set0_set)
                    .dst_binding(BIND_TLAS)
                    .dst_array_element(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buf_info),
            );
        }
        self.update_set0(&writes, &[]);
    }

    fn write_null_buffer(&self, heap: DescHeapHandle, slot: u32) {
        self.write_all_null_views(slot);
        self.record_slot(
            heap,
            slot,
            SlotMask::STORAGE_BUFFER | SlotMask::UNIFORM_TEXEL | SlotMask::STORAGE_TEXEL,
        );
    }

    fn record_slot(&self, heap: DescHeapHandle, slot: u32, mask: SlotMask) {
        if let Some(entry) = self.heaps.read().unwrap().get(&heap) {
            let mut slots = entry.slots.write().unwrap();
            if let Some(cell) = slots.get_mut(slot as usize) {
                *cell = mask;
            }
        }
    }

    fn alloc_static_sampler_set(
        &self,
        layout: vk::DescriptorSetLayout,
    ) -> BackendResult<vk::DescriptorSet> {
        let mut pools = self.static_sampler_pools.lock().unwrap();
        let layouts = [layout];
        if let Some(&pool) = pools.last() {
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            if let Ok(sets) = unsafe { self.device.raw.allocate_descriptor_sets(&info) } {
                return Ok(sets[0]);
            }
        }

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLER)
            .descriptor_count(256 * 64)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(256)
            .pool_sizes(&pool_sizes);
        let new_pool = unsafe {
            self.device
                .raw
                .create_descriptor_pool(&pool_info, None)
                .map_err(|e| vk_err("create static sampler pool", e))?
        };
        pools.push(new_pool);

        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(new_pool)
            .set_layouts(&layouts);
        let sets = unsafe {
            self.device
                .raw
                .allocate_descriptor_sets(&info)
                .map_err(|e| vk_err("allocate static sampler set", e))?
        };
        Ok(sets[0])
    }
}

impl Drop for DescriptorManager {
    fn drop(&mut self) {
        unsafe {
            for &layout in self.pipeline_layouts.get_mut().unwrap().values() {
                self.device.raw.destroy_pipeline_layout(layout, None);
            }
            for &ss in self.static_sampler_sets.get_mut().unwrap().values() {
                self.device
                    .raw
                    .destroy_descriptor_set_layout(ss.layout, None);
            }
            for &pool in self.static_sampler_pools.get_mut().unwrap().iter() {
                self.device.raw.destroy_descriptor_pool(pool, None);
            }
            for &sampler in self.samplers.get_mut().unwrap().values() {
                self.device.raw.destroy_sampler(sampler, None);
            }
            self.device
                .raw
                .destroy_descriptor_set_layout(self.empty_set_layout, None);
            self.device
                .raw
                .destroy_descriptor_pool(self.set0_pool, None);
            self.device
                .raw
                .destroy_descriptor_set_layout(self.set0_layout, None);
        }
        self.resources.destroy_image(self.null_res.image_id);
        self.resources.destroy_buffer(self.null_res.buffer_id);
    }
}

fn create_null_resources(resources: &ResourceStore) -> BackendResult<NullResources> {
    let buffer_id = resources.create_buffer(
        MemoryKind::Upload,
        MemoryPool::Upload,
        NULL_BUFFER_SIZE,
        true,
        false,
    )?;
    if let Some(ptr) = resources.buffer_mapped_ptr(buffer_id) {
        unsafe {
            std::ptr::write_bytes(ptr, 0, NULL_BUFFER_SIZE as usize);
        }
    }
    let buffer = resources
        .get_buffer(buffer_id)
        .ok_or(BackendError::InvalidHandle("buffer"))?
        .buffer;
    let buffer_view = match resources.get_or_create_buffer_view(
        buffer_id,
        vk::Format::R32_UINT,
        0,
        NULL_BUFFER_SIZE,
    ) {
        Ok(v) => v,
        Err(e) => {
            resources.destroy_buffer(buffer_id);
            return Err(e);
        }
    };
    let img_desc = ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: 1,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 0,
        flags: 0x4,
    };
    let image_id = match resources.create_image(MemoryPool::Textures, &img_desc, 0, &[], None) {
        Ok(id) => id,
        Err(e) => {
            resources.destroy_buffer(buffer_id);
            return Err(e);
        }
    };
    let image_view = match resources.get_or_create_image_view(
        image_id,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageAspectFlags::COLOR,
        0,
        1,
        0,
        1,
        vk::ComponentMapping::default(),
    ) {
        Ok(v) => v,
        Err(e) => {
            resources.destroy_image(image_id);
            resources.destroy_buffer(buffer_id);
            return Err(e);
        }
    };
    Ok(NullResources {
        buffer_id,
        buffer,
        buffer_view,
        image_id,
        image_view,
    })
}

fn vk_err(op: &str, err: vk::Result) -> BackendError {
    BackendError::Driver {
        code: err.as_raw() as i64,
        message: format!("{op}: {err:?}"),
    }
}

fn decode_d3d12_filter(
    filter: u32,
) -> (
    vk::Filter,
    vk::Filter,
    vk::SamplerMipmapMode,
    bool,
    bool,
    vk::SamplerReductionMode,
) {
    let reduction_bits = (filter >> 7) & 3;
    let (compare_enable, reduction) = match reduction_bits {
        1 => (true, vk::SamplerReductionMode::WEIGHTED_AVERAGE),
        2 => (false, vk::SamplerReductionMode::MIN),
        3 => (false, vk::SamplerReductionMode::MAX),
        _ => (false, vk::SamplerReductionMode::WEIGHTED_AVERAGE),
    };
    let aniso = (filter & 0x40) != 0;
    let min_linear = aniso || (filter & 0x10) != 0;
    let mag_linear = aniso || (filter & 0x04) != 0;
    let mip_linear = aniso || (filter & 0x01) != 0;
    (
        if mag_linear {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        },
        if min_linear {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        },
        if mip_linear {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        },
        aniso,
        compare_enable,
        reduction,
    )
}

fn d3d12_address_mode(mode: u32) -> vk::SamplerAddressMode {
    match mode {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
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
        _ => vk::CompareOp::NEVER,
    }
}

fn classify_border_color(rgba: [f32; 4]) -> (vk::BorderColor, bool) {
    if rgba == [0.0, 0.0, 0.0, 0.0] {
        (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, false)
    } else if rgba == [0.0, 0.0, 0.0, 1.0] {
        (vk::BorderColor::FLOAT_OPAQUE_BLACK, false)
    } else if rgba == [1.0, 1.0, 1.0, 1.0] {
        (vk::BorderColor::FLOAT_OPAQUE_WHITE, false)
    } else {
        (vk::BorderColor::FLOAT_CUSTOM_EXT, true)
    }
}

fn fallback_standard_border_color(rgba: [f32; 4]) -> vk::BorderColor {
    if rgba[3] < 0.5 {
        vk::BorderColor::FLOAT_TRANSPARENT_BLACK
    } else if rgba[0] + rgba[1] + rgba[2] > 1.5 {
        vk::BorderColor::FLOAT_OPAQUE_WHITE
    } else {
        vk::BorderColor::FLOAT_OPAQUE_BLACK
    }
}

fn static_to_sampler_desc(s: &StaticSamplerDesc) -> SamplerDesc {
    let border_color = match s.border_color {
        1 => [0.0, 0.0, 0.0, 1.0],
        2 => [1.0, 1.0, 1.0, 1.0],
        _ => [0.0, 0.0, 0.0, 0.0],
    };
    SamplerDesc {
        filter: s.filter,
        address_u: s.address_u,
        address_v: s.address_v,
        address_w: s.address_w,
        mip_lod_bias: s.mip_lod_bias,
        max_anisotropy: s.max_anisotropy,
        comparison_func: s.comparison_func,
        border_color,
        min_lod: s.min_lod,
        max_lod: s.max_lod,
    }
}

fn srv_dimension_to_vk(dim: u32) -> vk::ImageViewType {
    match dim {
        2 => vk::ImageViewType::TYPE_1D,
        3 => vk::ImageViewType::TYPE_1D_ARRAY,
        4 | 6 => vk::ImageViewType::TYPE_2D,
        5 | 7 => vk::ImageViewType::TYPE_2D_ARRAY,
        8 => vk::ImageViewType::TYPE_3D,
        9 => vk::ImageViewType::CUBE,
        10 => vk::ImageViewType::CUBE_ARRAY,
        _ => vk::ImageViewType::TYPE_2D,
    }
}

fn uav_dimension_to_vk(dim: u32) -> vk::ImageViewType {
    match dim {
        2 => vk::ImageViewType::TYPE_1D,
        3 => vk::ImageViewType::TYPE_1D_ARRAY,
        4 | 6 => vk::ImageViewType::TYPE_2D,
        5 | 7 => vk::ImageViewType::TYPE_2D_ARRAY,
        8 => vk::ImageViewType::TYPE_3D,
        _ => vk::ImageViewType::TYPE_2D,
    }
}

fn resolve_uav_view_layers(
    view_type: vk::ImageViewType,
    first_array_slice: u32,
    array_size: u32,
) -> (vk::ImageViewType, u32, u32) {
    if view_type == vk::ImageViewType::TYPE_3D {
        if first_array_slice > 0 {
            let count = if array_size == u32::MAX {
                vk::REMAINING_ARRAY_LAYERS
            } else {
                array_size.max(1)
            };
            return (vk::ImageViewType::TYPE_2D_ARRAY, first_array_slice, count);
        }
        return (vk::ImageViewType::TYPE_3D, 0, 1);
    }
    let layer_count = match view_type {
        vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_2D => 1,
        _ => {
            if array_size == 0 || array_size == u32::MAX {
                vk::REMAINING_ARRAY_LAYERS
            } else {
                array_size
            }
        }
    };
    (view_type, first_array_slice, layer_count)
}

fn resolve_image_aspect(
    img_aspect: vk::ImageAspectFlags,
    vk_fmt: vk::Format,
    dxgi_fmt: DxgiFormat,
    plane_slice: u32,
) -> vk::ImageAspectFlags {
    if is_depth_dxgi(dxgi_fmt) || img_aspect.contains(vk::ImageAspectFlags::DEPTH) {
        let is_stencil_fmt = matches!(dxgi_fmt.0, 22 | 47);
        if (plane_slice == 1 || is_stencil_fmt) && img_aspect.contains(vk::ImageAspectFlags::STENCIL)
        {
            return vk::ImageAspectFlags::STENCIL;
        }
        if img_aspect.contains(vk::ImageAspectFlags::DEPTH) {
            return vk::ImageAspectFlags::DEPTH;
        }
    }
    let fmt_aspect = vk_format_aspect(vk_fmt);
    if fmt_aspect.contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
        if plane_slice == 1 {
            vk::ImageAspectFlags::STENCIL
        } else {
            vk::ImageAspectFlags::DEPTH
        }
    } else {
        fmt_aspect
    }
}

fn resolve_srv_layer_count(
    view_type: vk::ImageViewType,
    first_slice: u32,
    array_size: u32,
    img_layers: u32,
) -> u32 {
    match view_type {
        vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_3D => 1,
        vk::ImageViewType::CUBE => 6,
        vk::ImageViewType::CUBE_ARRAY => {
            if array_size == 0 || array_size == u32::MAX {
                vk::REMAINING_ARRAY_LAYERS
            } else if first_slice.saturating_add(array_size.saturating_mul(6)) <= img_layers {
                array_size * 6
            } else {
                array_size
            }
        }
        _ => {
            if array_size == 0 || array_size == u32::MAX {
                vk::REMAINING_ARRAY_LAYERS
            } else {
                array_size
            }
        }
    }
}

fn decode_component_mapping(
    mapping: ComponentMapping,
    aspect: vk::ImageAspectFlags,
) -> vk::ComponentMapping {
    let is_stencil = aspect == vk::ImageAspectFlags::STENCIL;
    if mapping.0 == 0 {
        return if is_stencil {
            vk::ComponentMapping {
                r: vk::ComponentSwizzle::ZERO,
                g: vk::ComponentSwizzle::R,
                b: vk::ComponentSwizzle::ZERO,
                a: vk::ComponentSwizzle::ONE,
            }
        } else {
            vk::ComponentMapping::default()
        };
    }
    let swz = |shift: u32| {
        let ch = (mapping.0 >> shift) & 7;
        if is_stencil {
            match ch {
                0 | 2 | 4 => vk::ComponentSwizzle::ZERO,
                1 => vk::ComponentSwizzle::R,
                3 | 5 => vk::ComponentSwizzle::ONE,
                _ => vk::ComponentSwizzle::IDENTITY,
            }
        } else {
            match ch {
                0 => vk::ComponentSwizzle::R,
                1 => vk::ComponentSwizzle::G,
                2 => vk::ComponentSwizzle::B,
                3 => vk::ComponentSwizzle::A,
                4 => vk::ComponentSwizzle::ZERO,
                5 => vk::ComponentSwizzle::ONE,
                _ => vk::ComponentSwizzle::IDENTITY,
            }
        }
    };
    vk::ComponentMapping {
        r: swz(0),
        g: swz(3),
        b: swz(6),
        a: swz(9),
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

fn clamp_storage_buffer_range(range: u64, avail: u64, max_range: u64) -> u64 {
    if max_range == 0 {
        return range;
    }
    if range == vk::WHOLE_SIZE {
        if avail <= max_range {
            vk::WHOLE_SIZE
        } else {
            max_range
        }
    } else {
        range.min(max_range)
    }
}

pub fn resolve_cbv_range(
    offset: u64,
    max_range: u64,
    size_in_bytes: u32,
    min_align: u64,
) -> (u64, u64) {
    let align = min_align.max(1);
    let aligned_offset = (offset / align) * align;
    let delta = offset - aligned_offset;
    let avail = max_range.saturating_add(delta);
    let range = (size_in_bytes as u64).saturating_add(delta).min(avail);
    (aligned_offset, range)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_cbv_range_preserves_16_byte_aligned_offsets() {
        assert_eq!(resolve_cbv_range(16, 512 - 16, 64, 16), (16, 64));
        assert_eq!(resolve_cbv_range(48, 512 - 48, 128, 16), (48, 128));
        assert_eq!(resolve_cbv_range(496, 16, 64, 16), (496, 16));
        assert_eq!(resolve_cbv_range(24, 512 - 24, 32, 16), (16, 40));
        assert_eq!(resolve_cbv_range(48, 512 - 48, 64, 0), (48, 64));
    }

    #[test]
    fn stencil_srv_component_mapping_swizzles_g_from_r() {
        let default_stencil =
            decode_component_mapping(ComponentMapping(0), vk::ImageAspectFlags::STENCIL);
        assert_eq!(default_stencil.r, vk::ComponentSwizzle::ZERO);
        assert_eq!(default_stencil.g, vk::ComponentSwizzle::R);
        assert_eq!(default_stencil.b, vk::ComponentSwizzle::ZERO);
        assert_eq!(default_stencil.a, vk::ComponentSwizzle::ONE);

        let identity_stencil =
            decode_component_mapping(ComponentMapping(0x1688), vk::ImageAspectFlags::STENCIL);
        assert_eq!(identity_stencil.r, vk::ComponentSwizzle::ZERO);
        assert_eq!(identity_stencil.g, vk::ComponentSwizzle::R);
        assert_eq!(identity_stencil.b, vk::ComponentSwizzle::ZERO);
        assert_eq!(identity_stencil.a, vk::ComponentSwizzle::ONE);

        let gggg = ComponentMapping(1 | (1 << 3) | (1 << 6) | (1 << 9) | (1 << 12));
        let gggg_stencil = decode_component_mapping(gggg, vk::ImageAspectFlags::STENCIL);
        assert_eq!(gggg_stencil.r, vk::ComponentSwizzle::R);
        assert_eq!(gggg_stencil.g, vk::ComponentSwizzle::R);
        assert_eq!(gggg_stencil.b, vk::ComponentSwizzle::R);
        assert_eq!(gggg_stencil.a, vk::ComponentSwizzle::R);

        let default_color =
            decode_component_mapping(ComponentMapping(0), vk::ImageAspectFlags::COLOR);
        assert_eq!(default_color.r, vk::ComponentSwizzle::IDENTITY);
        assert_eq!(default_color.g, vk::ComponentSwizzle::IDENTITY);
        assert_eq!(default_color.b, vk::ComponentSwizzle::IDENTITY);
        assert_eq!(default_color.a, vk::ComponentSwizzle::IDENTITY);

        let identity_depth =
            decode_component_mapping(ComponentMapping(0x1688), vk::ImageAspectFlags::DEPTH);
        assert_eq!(identity_depth.r, vk::ComponentSwizzle::R);
        assert_eq!(identity_depth.g, vk::ComponentSwizzle::G);
        assert_eq!(identity_depth.b, vk::ComponentSwizzle::B);
        assert_eq!(identity_depth.a, vk::ComponentSwizzle::A);

        let gggg_color = decode_component_mapping(gggg, vk::ImageAspectFlags::COLOR);
        assert_eq!(gggg_color.r, vk::ComponentSwizzle::G);
        assert_eq!(gggg_color.g, vk::ComponentSwizzle::G);
        assert_eq!(gggg_color.b, vk::ComponentSwizzle::G);
        assert_eq!(gggg_color.a, vk::ComponentSwizzle::G);
    }

    #[test]
    fn resolve_uav_view_layers_switches_tex3d_with_first_w_slice_to_2d_array() {
        assert_eq!(
            resolve_uav_view_layers(vk::ImageViewType::TYPE_3D, 0, 4),
            (vk::ImageViewType::TYPE_3D, 0, 1)
        );
        assert_eq!(
            resolve_uav_view_layers(vk::ImageViewType::TYPE_3D, 2, 4),
            (vk::ImageViewType::TYPE_2D_ARRAY, 2, 4)
        );
        assert_eq!(
            resolve_uav_view_layers(vk::ImageViewType::TYPE_3D, 3, 0),
            (vk::ImageViewType::TYPE_2D_ARRAY, 3, 1)
        );
        assert_eq!(
            resolve_uav_view_layers(vk::ImageViewType::TYPE_3D, 1, u32::MAX),
            (vk::ImageViewType::TYPE_2D_ARRAY, 1, vk::REMAINING_ARRAY_LAYERS)
        );
        assert_eq!(
            resolve_uav_view_layers(vk::ImageViewType::TYPE_2D_ARRAY, 2, 0),
            (vk::ImageViewType::TYPE_2D_ARRAY, 2, vk::REMAINING_ARRAY_LAYERS)
        );
    }
}

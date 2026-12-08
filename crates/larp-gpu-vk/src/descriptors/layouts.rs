use super::*;
use std::collections::HashSet;

pub(super) fn pre_rast_static_sampler_stages(has_mesh: bool) -> vk::ShaderStageFlags {
    let mut flags = vk::ShaderStageFlags::VERTEX
        | vk::ShaderStageFlags::GEOMETRY
        | vk::ShaderStageFlags::COMPUTE;
    if has_mesh {
        flags |= vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::TASK_EXT;
    }
    flags
}

pub(super) fn frag_static_sampler_stages() -> vk::ShaderStageFlags {
    vk::ShaderStageFlags::FRAGMENT
}

pub(super) fn static_sampler_layout_flags(descbuf: bool) -> vk::DescriptorSetLayoutCreateFlags {
    if descbuf {
        vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT
            | vk::DescriptorSetLayoutCreateFlags::EMBEDDED_IMMUTABLE_SAMPLERS_EXT
    } else {
        vk::DescriptorSetLayoutCreateFlags::empty()
    }
}

pub(super) fn set0_layout_flags(descbuf: bool) -> vk::DescriptorSetLayoutCreateFlags {
    if descbuf {
        vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT
    } else {
        vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL
    }
}

// `update_unused_ok` is the device's updateUnusedWhilePending support; descbuf layouts forbid both (VUID 08002).
pub(super) fn set0_binding_flags(
    descbuf: bool,
    update_unused_ok: bool,
) -> vk::DescriptorBindingFlags {
    if descbuf {
        return vk::DescriptorBindingFlags::PARTIALLY_BOUND;
    }
    let mut flags =
        vk::DescriptorBindingFlags::UPDATE_AFTER_BIND | vk::DescriptorBindingFlags::PARTIALLY_BOUND;
    if update_unused_ok {
        flags |= vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING;
    }
    flags
}

pub(super) fn unique_sampler_count<'a>(
    existing: impl IntoIterator<Item = &'a Vec<(u32, SamplerKey)>>,
    new: &[(u32, SamplerKey)],
) -> usize {
    existing
        .into_iter()
        .flat_map(|k| k.iter())
        .chain(new.iter())
        .map(|&(_, s)| s)
        .collect::<HashSet<SamplerKey>>()
        .len()
}

pub(super) fn check_embedded_sampler_limits(
    unique_samplers: usize,
    layout_bindings: usize,
    max_samplers: u32,
    max_bindings: u32,
) -> Result<(), String> {
    if unique_samplers > max_samplers as usize {
        return Err(format!(
            "embedded immutable samplers: {unique_samplers} unique samplers exceed maxEmbeddedImmutableSamplers {max_samplers}"
        ));
    }
    if layout_bindings > max_bindings as usize {
        return Err(format!(
            "embedded immutable samplers: {layout_bindings} bindings exceed maxEmbeddedImmutableSamplerBindings {max_bindings}"
        ));
    }
    Ok(())
}

pub(super) fn build_set0_layout(
    device: &VkDevice,
    descbuf: bool,
    view_slots: u32,
    sampler_slots: u32,
    tlas_count: u32,
    tlas_type: vk::DescriptorType,
    tlas_needs_serial: bool,
) -> BackendResult<vk::DescriptorSetLayout> {
    let bind_flags = set0_binding_flags(descbuf, device.has_update_unused_while_pending);
    let tlas_flags = if tlas_needs_serial {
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
        .flags(set0_layout_flags(descbuf))
        .bindings(&bindings)
        .push_next(&mut flags_info);

    unsafe {
        device
            .raw
            .create_descriptor_set_layout(&layout_info, None)
            .map_err(|e| vk_err("create set0 descriptor set layout", e))
    }
}

pub(super) fn build_empty_set_layout(
    device: &VkDevice,
    descbuf: bool,
) -> BackendResult<vk::DescriptorSetLayout> {
    let flags = if descbuf {
        vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT
    } else {
        vk::DescriptorSetLayoutCreateFlags::empty()
    };
    let info = vk::DescriptorSetLayoutCreateInfo::default().flags(flags);
    unsafe {
        device
            .raw
            .create_descriptor_set_layout(&info, None)
            .map_err(|e| vk_err("create empty descriptor set layout", e))
    }
}

impl DescriptorManager {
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
        stage_flags: vk::ShaderStageFlags,
    ) -> BackendResult<StaticSamplerSet> {
        let mut samplers_key = Vec::with_capacity(samplers.len());
        let already_ordered = samplers
            .windows(2)
            .all(|w| w[0].shader_register < w[1].shader_register);
        if already_ordered {
            for s in samplers {
                samplers_key.push((s.shader_register, SamplerKey::from_desc(&static_to_sampler_desc(s))));
            }
        } else {
            let mut ordered: Vec<&StaticSamplerDesc> = samplers.iter().collect();
            ordered.sort_by_key(|s| s.shader_register);
            ordered.dedup_by_key(|s| s.shader_register);
            for s in ordered {
                samplers_key.push((s.shader_register, SamplerKey::from_desc(&static_to_sampler_desc(s))));
            }
        }
        let cache_key = (stage_flags.as_raw(), samplers_key);

        {
            let cache = self.static_sampler_sets.read().unwrap();
            if let Some(&existing) = cache.get(&cache_key) {
                return Ok(existing);
            }
        }

        let mut resolved = Vec::with_capacity(cache_key.1.len());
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
        if let Some(&existing) = cache.get(&cache_key) {
            return Ok(existing);
        }

        let descbuf = self.device.uses_descriptor_buffer();
        if let Some(caps) = self.device.desc_buffer.as_ref() {
            let unique = unique_sampler_count(cache.keys().map(|(_, v)| v), &cache_key.1);
            check_embedded_sampler_limits(
                unique,
                resolved.len(),
                caps.max_embedded_samplers,
                caps.max_embedded_sampler_bindings,
            )
            .map_err(BackendError::Unsupported)?;
        }

        let sampler_handles: Vec<[vk::Sampler; 1]> = resolved.iter().map(|&(_, s)| [s]).collect();
        let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = resolved
            .iter()
            .enumerate()
            .map(|(i, &(reg, _))| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(reg)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .stage_flags(stage_flags)
                    .immutable_samplers(&sampler_handles[i])
            })
            .collect();

        let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(static_sampler_layout_flags(descbuf))
            .bindings(&bindings);
        let layout = unsafe {
            self.device
                .raw
                .create_descriptor_set_layout(&layout_info, None)
                .map_err(|e| vk_err("create static sampler set layout", e))?
        };

        // Embedded samplers live in the layout itself, so descbuf mode allocates no set.
        let set = if descbuf {
            vk::DescriptorSet::null()
        } else {
            match self.alloc_static_sampler_set(layout) {
                Ok(s) => s,
                Err(err) => {
                    unsafe {
                        self.device.raw.destroy_descriptor_set_layout(layout, None);
                    }
                    return Err(err);
                }
            }
        };

        let result = StaticSamplerSet { layout, set };
        cache.insert(cache_key, result);
        Ok(result)
    }

    pub fn create_pipeline_layout(
        &self,
        stage0_samplers: &[StaticSamplerDesc],
        ps_samplers: &[StaticSamplerDesc],
    ) -> BackendResult<(
        vk::PipelineLayout,
        Option<SamplerSetBind>,
        Option<SamplerSetBind>,
    )> {
        let s1_stages = pre_rast_static_sampler_stages(self.device.ext_mesh_shader.is_some());
        let s1 = if stage0_samplers.is_empty() {
            None
        } else {
            Some(self.get_or_create_static_sampler_set(stage0_samplers, s1_stages)?)
        };
        let s2 = if ps_samplers.is_empty() {
            None
        } else {
            Some(self.get_or_create_static_sampler_set(ps_samplers, frag_static_sampler_stages())?)
        };

        let l1 = s1.map_or(self.empty_set_layout, |s| s.layout);
        let l2 = s2.map_or(self.empty_set_layout, |s| s.layout);
        let layout = self.get_or_create_pipeline_layout_raw(l1, l2)?;
        let bind = |s: StaticSamplerSet| {
            if self.device.uses_descriptor_buffer() {
                SamplerSetBind::Embedded
            } else {
                SamplerSetBind::Set(s.set)
            }
        };
        Ok((layout, s1.map(bind), s2.map(bind)))
    }

    pub fn create_pre_rast_pipeline_layout(
        &self,
        stage0_samplers: &[StaticSamplerDesc],
    ) -> BackendResult<vk::PipelineLayout> {
        let s1_stages = pre_rast_static_sampler_stages(self.device.ext_mesh_shader.is_some());
        let l1 = if stage0_samplers.is_empty() {
            self.empty_set_layout
        } else {
            self.get_or_create_static_sampler_set(stage0_samplers, s1_stages)?
                .layout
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
            self.get_or_create_static_sampler_set(ps_samplers, frag_static_sampler_stages())?
                .layout
        };
        self.get_or_create_pipeline_layout_raw(vk::DescriptorSetLayout::null(), l2)
    }

    pub(super) fn get_or_create_pipeline_layout_raw(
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
            slots: SlotMasks::new(clamped as usize),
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
        if gpu_va == 0 {
            return;
        }
        // Descriptor-buffer TLAS descriptors take the AS device address, not the D3D12 VA.
        let addr = match self.device.ext_accel_struct.as_ref() {
            Some(ext) if self.device.uses_descriptor_buffer() => unsafe {
                ext.get_acceleration_structure_device_address(
                    &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                        .acceleration_structure(accel),
                )
            },
            _ => 0,
        };
        self.tlas_by_va
            .write()
            .unwrap()
            .insert(gpu_va, (accel, addr));
    }

    pub fn unregister_tlas_handle(&self, gpu_va: u64, accel: vk::AccelerationStructureKHR) {
        let mut map = self.tlas_by_va.write().unwrap();
        if map.get(&gpu_va).map(|e| e.0) == Some(accel) {
            map.remove(&gpu_va);
        }
    }
}

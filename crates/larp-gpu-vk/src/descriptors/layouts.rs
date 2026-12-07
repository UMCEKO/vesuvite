use super::*;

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
}

use super::*;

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
            &device,
            SPV_INDIRECT_CLAMP,
            size_of::<IndirectClampPush>() as u32,
        )?;
        let card_compare =
            create_bda_compute_pass(&device,SPV_CARD_COMPARE, size_of::<CardComparePush>() as u32)?;
        let card_fetch =
            create_bda_compute_pass(&device,SPV_CARD_FETCH, size_of::<CardFetchPush>() as u32)?;
        let rt_decode_indices = create_bda_compute_pass(
            &device,
            SPV_RT_DECODE_INDICES,
            size_of::<RtDecodeIndicesPush>() as u32,
        )?;
        let rt_decode_positions = create_bda_compute_pass(
            &device,
            SPV_RT_DECODE_POSITIONS,
            size_of::<RtDecodePositionsPush>() as u32,
        )?;
        let rt_build_instances = create_bda_compute_pass(
            &device,
            SPV_RT_BUILD_INSTANCES,
            size_of::<RtBuildInstancesPush>() as u32,
        )?;
        let rt_copy_triangles = create_bda_compute_pass(
            &device,
            SPV_RT_COPY_TRIANGLES,
            size_of::<RtCopyTrianglesPush>() as u32,
        )?;
        let rt_copy_pool =
            create_bda_compute_pass(&device,SPV_RT_COPY_POOL, size_of::<RtCopyPoolPush>() as u32)?;
        let retile = create_bda_compute_pass(&device,SPV_RETILE, size_of::<RetilePush>() as u32)?;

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

        let extract_bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let extract_pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(RING_SETS)];
        let extract_ring = create_descriptor_ring(&device, &extract_bindings, &extract_pool_sizes)?;
        let extract_push = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(size_of::<depth_extract::DepthExtractPush>() as u32);
        let extract_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&extract_ring.set_layout))
            .push_constant_ranges(std::slice::from_ref(&extract_push));
        let extract_layout = unsafe { raw.create_pipeline_layout(&extract_layout_info, None) }
            .map_err(|e| vk_err("create_extract_layout", e))?;
        let extract_frag = depth_extract::create_extract_frag(raw)?;
        let extract_d32 = depth_extract::build_extract_pipeline(
            &device,
            depth_vert,
            extract_frag,
            extract_layout,
            vk::Format::D32_SFLOAT,
        );
        let extract_d32s8 = depth_extract::build_extract_pipeline(
            &device,
            depth_vert,
            extract_frag,
            extract_layout,
            vk::Format::D32_SFLOAT_S8_UINT,
        );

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
            retile,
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
            extract_ring,
            extract_layout,
            extract_frag,
            extract_d32,
            extract_d32s8,
        })
    }
}

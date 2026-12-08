use super::*;

impl VkDevice {
    pub fn new(
        instance: Arc<VkInstance>,
        extra_device_exts: &[CString],
    ) -> BackendResult<Arc<Self>> {
        let pdevice = instance.physical_device;
        let vk_inst = &instance.instance;

        let avail_exts = unsafe { vk_inst.enumerate_device_extension_properties(pdevice) }
            .map_err(|e| vk_err("vkEnumerateDeviceExtensionProperties", e))?;

        if !has_ext(&avail_exts, vk::KHR_SWAPCHAIN_NAME) {
            return Err(BackendError::Unsupported(
                "missing required VK_KHR_swapchain extension".into(),
            ));
        }

        let has_descriptor_buffer = has_ext(&avail_exts, vk::EXT_DESCRIPTOR_BUFFER_NAME);
        let has_mutable_desc = has_ext(&avail_exts, vk::EXT_MUTABLE_DESCRIPTOR_TYPE_NAME);
        let has_gpl = has_ext(&avail_exts, vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME)
            && has_ext(&avail_exts, vk::KHR_PIPELINE_LIBRARY_NAME);
        let has_mesh_shader = has_ext(&avail_exts, vk::EXT_MESH_SHADER_NAME);
        let has_accel_struct = has_ext(&avail_exts, vk::KHR_ACCELERATION_STRUCTURE_NAME)
            && has_ext(&avail_exts, vk::KHR_DEFERRED_HOST_OPERATIONS_NAME);
        let has_ray_query = has_accel_struct && has_ext(&avail_exts, vk::KHR_RAY_QUERY_NAME);
        let has_memory_budget = has_ext(&avail_exts, vk::EXT_MEMORY_BUDGET_NAME);
        let has_robustness2 = has_ext(&avail_exts, vk::EXT_ROBUSTNESS2_NAME);
        let has_depth_clip = has_ext(&avail_exts, vk::EXT_DEPTH_CLIP_ENABLE_NAME);
        let has_unused_attachments =
            has_ext(&avail_exts, vk::EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_NAME);
        let has_maintenance5 = has_ext(&avail_exts, vk::KHR_MAINTENANCE5_NAME);
        let has_maintenance8 = has_ext(&avail_exts, KHR_MAINTENANCE8_NAME);
        let has_pipeline_binary_ext = has_ext(&avail_exts, KHR_PIPELINE_BINARY_NAME);
        let has_custom_border = has_ext(&avail_exts, vk::EXT_CUSTOM_BORDER_COLOR_NAME);
        let has_image_2d_of_3d = has_ext(&avail_exts, vk::EXT_IMAGE_2D_VIEW_OF_3D_NAME);
        let has_image_sliced_3d = has_ext(&avail_exts, vk::EXT_IMAGE_SLICED_VIEW_OF_3D_NAME);
        let has_interlock = has_ext(&avail_exts, vk::EXT_FRAGMENT_SHADER_INTERLOCK_NAME);
        let has_image_int64 = has_ext(&avail_exts, vk::EXT_SHADER_IMAGE_ATOMIC_INT64_NAME);
        let has_calibrated_ts_ext = has_ext(&avail_exts, vk::EXT_CALIBRATED_TIMESTAMPS_NAME);
        let has_calibrated_ts_khr = has_ext(&avail_exts, vk::KHR_CALIBRATED_TIMESTAMPS_NAME);
        let has_low_latency2 = has_ext(&avail_exts, vk::NV_LOW_LATENCY2_NAME);
        let has_optical_flow = has_ext(&avail_exts, vk::NV_OPTICAL_FLOW_NAME);
        let has_barycentric = has_ext(&avail_exts, vk::KHR_FRAGMENT_SHADER_BARYCENTRIC_NAME);
        let has_present_id = has_ext(&avail_exts, vk::KHR_PRESENT_ID_NAME);
        let has_present_wait = has_present_id && has_ext(&avail_exts, vk::KHR_PRESENT_WAIT_NAME);
        let has_swapchain_maint1 = instance.has_surface_maintenance1
            && has_ext(&avail_exts, vk::EXT_SWAPCHAIN_MAINTENANCE1_NAME);
        let has_diag_checkpoints = has_ext(&avail_exts, vk::NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_NAME);
        let has_device_fault = has_ext(&avail_exts, vk::EXT_DEVICE_FAULT_NAME);
        let has_vertex_divisor_khr = has_ext(&avail_exts, vk::KHR_VERTEX_ATTRIBUTE_DIVISOR_NAME);
        let has_vertex_divisor_ext = !has_vertex_divisor_khr
            && has_ext(&avail_exts, vk::EXT_VERTEX_ATTRIBUTE_DIVISOR_NAME);
        let has_vertex_divisor = has_vertex_divisor_khr || has_vertex_divisor_ext;
        let has_external_memory_host =
            has_ext(&avail_exts, ash::ext::external_memory_host::NAME);
        let has_eds3 = has_ext(&avail_exts, vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME);
        let has_smi_ext = has_ext(&avail_exts, vk::EXT_SHADER_MODULE_IDENTIFIER_NAME);

        let mut ext_names: Vec<&CStr> = vec![vk::KHR_SWAPCHAIN_NAME];
        let mut add_ext = |cond: bool, name: &'static CStr| {
            if cond && !ext_names.contains(&name) {
                ext_names.push(name);
            }
        };
        add_ext(has_mutable_desc, vk::EXT_MUTABLE_DESCRIPTOR_TYPE_NAME);
        add_ext(has_gpl, vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME);
        add_ext(has_gpl, vk::KHR_PIPELINE_LIBRARY_NAME);
        add_ext(has_mesh_shader, vk::EXT_MESH_SHADER_NAME);
        add_ext(has_accel_struct, vk::KHR_ACCELERATION_STRUCTURE_NAME);
        add_ext(has_accel_struct, vk::KHR_DEFERRED_HOST_OPERATIONS_NAME);
        add_ext(has_ray_query, vk::KHR_RAY_QUERY_NAME);
        add_ext(has_memory_budget, vk::EXT_MEMORY_BUDGET_NAME);
        add_ext(has_robustness2, vk::EXT_ROBUSTNESS2_NAME);
        add_ext(has_depth_clip, vk::EXT_DEPTH_CLIP_ENABLE_NAME);
        add_ext(
            has_unused_attachments,
            vk::EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_NAME,
        );
        add_ext(has_maintenance5, vk::KHR_MAINTENANCE5_NAME);
        add_ext(has_custom_border, vk::EXT_CUSTOM_BORDER_COLOR_NAME);
        add_ext(has_image_2d_of_3d, vk::EXT_IMAGE_2D_VIEW_OF_3D_NAME);
        add_ext(has_image_sliced_3d, vk::EXT_IMAGE_SLICED_VIEW_OF_3D_NAME);
        add_ext(has_interlock, vk::EXT_FRAGMENT_SHADER_INTERLOCK_NAME);
        add_ext(has_image_int64, vk::EXT_SHADER_IMAGE_ATOMIC_INT64_NAME);
        add_ext(has_calibrated_ts_ext, vk::EXT_CALIBRATED_TIMESTAMPS_NAME);
        add_ext(
            !has_calibrated_ts_ext && has_calibrated_ts_khr,
            vk::KHR_CALIBRATED_TIMESTAMPS_NAME,
        );
        add_ext(has_low_latency2, vk::NV_LOW_LATENCY2_NAME);
        add_ext(has_optical_flow, vk::NV_OPTICAL_FLOW_NAME);
        add_ext(has_barycentric, vk::KHR_FRAGMENT_SHADER_BARYCENTRIC_NAME);
        add_ext(has_present_id, vk::KHR_PRESENT_ID_NAME);
        add_ext(has_present_wait, vk::KHR_PRESENT_WAIT_NAME);
        add_ext(has_swapchain_maint1, vk::EXT_SWAPCHAIN_MAINTENANCE1_NAME);
        add_ext(
            has_diag_checkpoints,
            vk::NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_NAME,
        );
        add_ext(has_device_fault, vk::EXT_DEVICE_FAULT_NAME);
        add_ext(
            has_vertex_divisor_khr,
            vk::KHR_VERTEX_ATTRIBUTE_DIVISOR_NAME,
        );
        add_ext(
            has_vertex_divisor_ext,
            vk::EXT_VERTEX_ATTRIBUTE_DIVISOR_NAME,
        );
        add_ext(
            has_external_memory_host,
            ash::ext::external_memory_host::NAME,
        );

        let mut all_ext_names: Vec<&CStr> = ext_names.clone();
        for ext in extra_device_exts {
            let cs = ext.as_c_str();
            if has_ext(&avail_exts, cs) && !all_ext_names.contains(&cs) {
                all_ext_names.push(cs);
            }
        }
        let mut ext_ptrs: Vec<*const std::ffi::c_char> =
            all_ext_names.iter().map(|s| s.as_ptr()).collect();

        let is_nvidia = instance.vendor_id == 0x10DE;
        let is_amd = instance.vendor_id == 0x1002;
        let copy_queue_env = std::env::var("LARP_VK_COPY_QUEUE").ok();
        let queue_families =
            unsafe { vk_inst.get_physical_device_queue_family_properties(pdevice) };
        let gfx_family = pick_graphics_family(&queue_families)
            .ok_or_else(|| BackendError::Unsupported("no graphics queue family found".into()))?;
        let gfx_count = queue_families[gfx_family as usize].queue_count;
        let compute_family = gfx_family;
        let compute_index = if gfx_count >= 2 { 1 } else { 0 };

        // Use a dedicated transfer family off AMD so RADV SDMA stays on graphics while buffers share concurrently.
        let (copy_family, copy_index) = pick_copy_queue(
            &queue_families,
            gfx_family,
            is_amd,
            copy_queue_env.as_deref(),
        );
        let copy_queue_count = queue_families[copy_family as usize].queue_count;
        let copy_queue_supports_sparse = queue_families[copy_family as usize]
            .queue_flags
            .contains(vk::QueueFlags::SPARSE_BINDING);

        let optical_flow_family = if has_optical_flow {
            pick_optical_flow_family(&queue_families)
        } else {
            None
        };

        let mut family_counts: BTreeMap<u32, u32> = BTreeMap::new();
        let mut request_queue = |fam: u32, idx: u32| {
            let entry = family_counts.entry(fam).or_insert(0);
            *entry = (*entry).max(idx + 1);
        };
        request_queue(gfx_family, 0);
        request_queue(compute_family, compute_index);
        request_queue(copy_family, copy_index);
        if let Some(of_fam) = optical_flow_family {
            request_queue(of_fam, 0);
        }

        let priorities = [1.0_f32; 4];
        let queue_create_infos: Vec<vk::DeviceQueueCreateInfo<'_>> = family_counts
            .iter()
            .map(|(&family, &count)| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&priorities[..count as usize])
            })
            .collect();

        let mut q_vk11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut q_vk12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut q_vk13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut q_desc_buf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
        let mut q_mutable = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default();
        let mut q_gpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
        let mut q_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut q_accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut q_ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        let mut q_robust2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut q_depth_clip = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
        let mut q_unused_att =
            vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default();
        let mut q_maint5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
        let mut q_maint8 = PhysicalDeviceMaintenance8FeaturesKHR::default();
        let mut q_pipeline_binary = PhysicalDevicePipelineBinaryFeaturesKHR::default();
        let mut q_custom_border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
        let mut q_img2d3d = vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT::default();
        let mut q_img_sliced_3d = vk::PhysicalDeviceImageSlicedViewOf3DFeaturesEXT::default();
        let mut q_interlock = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
        let mut q_img_i64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        let mut q_bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        let mut q_present_id = vk::PhysicalDevicePresentIdFeaturesKHR::default();
        let mut q_present_wait = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
        let mut q_optical_flow = vk::PhysicalDeviceOpticalFlowFeaturesNV::default();
        let mut q_swap_maint1 = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default();
        let mut q_vertex_divisor = vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR::default();
        let mut q_device_fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
        let mut q_eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
        let mut q_smi = vk::PhysicalDeviceShaderModuleIdentifierFeaturesEXT::default();

        let q_core = {
            let mut q_features = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut q_vk11)
                .push_next(&mut q_vk12)
                .push_next(&mut q_vk13);
            if has_descriptor_buffer {
                q_features = q_features.push_next(&mut q_desc_buf);
            }
            if has_mutable_desc {
                q_features = q_features.push_next(&mut q_mutable);
            }
            if has_gpl {
                q_features = q_features.push_next(&mut q_gpl);
            }
            if has_mesh_shader {
                q_features = q_features.push_next(&mut q_mesh);
            }
            if has_accel_struct {
                q_features = q_features.push_next(&mut q_accel);
            }
            if has_ray_query {
                q_features = q_features.push_next(&mut q_ray_query);
            }
            if has_robustness2 {
                q_features = q_features.push_next(&mut q_robust2);
            }
            if has_depth_clip {
                q_features = q_features.push_next(&mut q_depth_clip);
            }
            if has_unused_attachments {
                q_features = q_features.push_next(&mut q_unused_att);
            }
            if has_maintenance5 {
                q_features = q_features.push_next(&mut q_maint5);
            }
            if has_maintenance8 {
                q_features = q_features.push_next(&mut q_maint8);
            }
            if has_pipeline_binary_ext {
                q_features = q_features.push_next(&mut q_pipeline_binary);
            }
            if has_custom_border {
                q_features = q_features.push_next(&mut q_custom_border);
            }
            if has_image_2d_of_3d {
                q_features = q_features.push_next(&mut q_img2d3d);
            }
            if has_image_sliced_3d {
                q_features = q_features.push_next(&mut q_img_sliced_3d);
            }
            if has_interlock {
                q_features = q_features.push_next(&mut q_interlock);
            }
            if has_image_int64 {
                q_features = q_features.push_next(&mut q_img_i64);
            }
            if has_barycentric {
                q_features = q_features.push_next(&mut q_bary);
            }
            if has_present_id {
                q_features = q_features.push_next(&mut q_present_id);
            }
            if has_present_wait {
                q_features = q_features.push_next(&mut q_present_wait);
            }
            if has_optical_flow {
                q_features = q_features.push_next(&mut q_optical_flow);
            }
            if has_swapchain_maint1 {
                q_features = q_features.push_next(&mut q_swap_maint1);
            }
            if has_vertex_divisor {
                q_features = q_features.push_next(&mut q_vertex_divisor);
            }
            if has_device_fault {
                q_features = q_features.push_next(&mut q_device_fault);
            }
            if has_eds3 {
                q_features = q_features.push_next(&mut q_eds3);
            }
            if has_smi_ext {
                q_features = q_features.push_next(&mut q_smi);
            }
            unsafe { vk_inst.get_physical_device_features2(pdevice, &mut q_features) };
            q_features.features
        };
        // Shader emitter bounds-clamps buffer/descriptor access; keep HW robust access opt-in to avoid cold compile and runtime overhead.
        let robust_access = std::env::var("LARP_VK_ROBUST_ACCESS").as_deref() == Ok("1");
        let mut e_core = vk::PhysicalDeviceFeatures::default();
        e_core.robust_buffer_access = if robust_access {
            q_core.robust_buffer_access
        } else {
            vk::FALSE
        };
        e_core.full_draw_index_uint32 = q_core.full_draw_index_uint32;
        e_core.image_cube_array = q_core.image_cube_array;
        e_core.independent_blend = q_core.independent_blend;
        e_core.geometry_shader = q_core.geometry_shader;
        e_core.sample_rate_shading = q_core.sample_rate_shading;
        e_core.dual_src_blend = q_core.dual_src_blend;
        e_core.logic_op = q_core.logic_op;
        e_core.multi_draw_indirect = q_core.multi_draw_indirect;
        e_core.draw_indirect_first_instance = q_core.draw_indirect_first_instance;
        e_core.depth_clamp = q_core.depth_clamp;
        e_core.depth_bias_clamp = q_core.depth_bias_clamp;
        e_core.fill_mode_non_solid = q_core.fill_mode_non_solid;
        e_core.depth_bounds = q_core.depth_bounds;
        e_core.multi_viewport = q_core.multi_viewport;
        e_core.sampler_anisotropy = q_core.sampler_anisotropy;
        e_core.texture_compression_bc = q_core.texture_compression_bc;
        e_core.occlusion_query_precise = q_core.occlusion_query_precise;
        e_core.vertex_pipeline_stores_and_atomics = q_core.vertex_pipeline_stores_and_atomics;
        e_core.fragment_stores_and_atomics = q_core.fragment_stores_and_atomics;
        e_core.shader_image_gather_extended = q_core.shader_image_gather_extended;
        e_core.shader_resource_min_lod = q_core.shader_resource_min_lod;
        e_core.shader_storage_image_extended_formats = q_core.shader_storage_image_extended_formats;
        e_core.shader_storage_image_multisample = q_core.shader_storage_image_multisample;
        e_core.shader_storage_image_read_without_format =
            q_core.shader_storage_image_read_without_format;
        e_core.shader_storage_image_write_without_format =
            q_core.shader_storage_image_write_without_format;
        e_core.shader_clip_distance = q_core.shader_clip_distance;
        e_core.shader_cull_distance = q_core.shader_cull_distance;
        e_core.shader_int64 = q_core.shader_int64;
        e_core.shader_int16 = q_core.shader_int16;
        e_core.sparse_binding = q_core.sparse_binding;
        e_core.sparse_residency_buffer = q_core.sparse_residency_buffer;
        e_core.sparse_residency_aliased = q_core.sparse_residency_aliased;

        let mut e_vk11 = vk::PhysicalDeviceVulkan11Features::default();
        e_vk11.shader_draw_parameters = q_vk11.shader_draw_parameters;
        e_vk11.storage_buffer16_bit_access = q_vk11.storage_buffer16_bit_access;
        e_vk11.uniform_and_storage_buffer16_bit_access =
            q_vk11.uniform_and_storage_buffer16_bit_access;
        e_vk11.multiview = q_vk11.multiview;

        let mut e_vk12 = vk::PhysicalDeviceVulkan12Features::default();
        e_vk12.buffer_device_address = q_vk12.buffer_device_address;
        e_vk12.timeline_semaphore = q_vk12.timeline_semaphore;
        e_vk12.scalar_block_layout = q_vk12.scalar_block_layout;
        e_vk12.shader_float16 = q_vk12.shader_float16;
        e_vk12.shader_int8 = q_vk12.shader_int8;
        e_vk12.storage_buffer8_bit_access = q_vk12.storage_buffer8_bit_access;
        e_vk12.uniform_and_storage_buffer8_bit_access =
            q_vk12.uniform_and_storage_buffer8_bit_access;
        e_vk12.descriptor_indexing = q_vk12.descriptor_indexing;
        e_vk12.shader_uniform_buffer_array_non_uniform_indexing =
            q_vk12.shader_uniform_buffer_array_non_uniform_indexing;
        e_vk12.shader_sampled_image_array_non_uniform_indexing =
            q_vk12.shader_sampled_image_array_non_uniform_indexing;
        e_vk12.shader_storage_buffer_array_non_uniform_indexing =
            q_vk12.shader_storage_buffer_array_non_uniform_indexing;
        e_vk12.shader_storage_image_array_non_uniform_indexing =
            q_vk12.shader_storage_image_array_non_uniform_indexing;
        e_vk12.shader_uniform_texel_buffer_array_dynamic_indexing =
            q_vk12.shader_uniform_texel_buffer_array_dynamic_indexing;
        e_vk12.shader_storage_texel_buffer_array_dynamic_indexing =
            q_vk12.shader_storage_texel_buffer_array_dynamic_indexing;
        e_vk12.shader_uniform_texel_buffer_array_non_uniform_indexing =
            q_vk12.shader_uniform_texel_buffer_array_non_uniform_indexing;
        e_vk12.shader_storage_texel_buffer_array_non_uniform_indexing =
            q_vk12.shader_storage_texel_buffer_array_non_uniform_indexing;
        e_vk12.descriptor_binding_partially_bound = q_vk12.descriptor_binding_partially_bound;
        e_vk12.descriptor_binding_uniform_buffer_update_after_bind =
            q_vk12.descriptor_binding_uniform_buffer_update_after_bind;
        e_vk12.descriptor_binding_sampled_image_update_after_bind =
            q_vk12.descriptor_binding_sampled_image_update_after_bind;
        e_vk12.descriptor_binding_storage_image_update_after_bind =
            q_vk12.descriptor_binding_storage_image_update_after_bind;
        e_vk12.descriptor_binding_storage_buffer_update_after_bind =
            q_vk12.descriptor_binding_storage_buffer_update_after_bind;
        e_vk12.descriptor_binding_uniform_texel_buffer_update_after_bind =
            q_vk12.descriptor_binding_uniform_texel_buffer_update_after_bind;
        e_vk12.descriptor_binding_storage_texel_buffer_update_after_bind =
            q_vk12.descriptor_binding_storage_texel_buffer_update_after_bind;
        e_vk12.descriptor_binding_update_unused_while_pending =
            q_vk12.descriptor_binding_update_unused_while_pending;
        e_vk12.runtime_descriptor_array = q_vk12.runtime_descriptor_array;
        e_vk12.host_query_reset = q_vk12.host_query_reset;
        e_vk12.vulkan_memory_model = q_vk12.vulkan_memory_model;
        e_vk12.vulkan_memory_model_device_scope = q_vk12.vulkan_memory_model_device_scope;
        e_vk12.draw_indirect_count = q_vk12.draw_indirect_count;
        e_vk12.sampler_filter_minmax = q_vk12.sampler_filter_minmax;
        e_vk12.separate_depth_stencil_layouts = q_vk12.separate_depth_stencil_layouts;
        e_vk12.uniform_buffer_standard_layout = q_vk12.uniform_buffer_standard_layout;
        e_vk12.shader_subgroup_extended_types = q_vk12.shader_subgroup_extended_types;
        e_vk12.shader_output_viewport_index = q_vk12.shader_output_viewport_index;
        e_vk12.shader_output_layer = q_vk12.shader_output_layer;
        e_vk12.shader_buffer_int64_atomics = q_vk12.shader_buffer_int64_atomics;
        e_vk12.shader_shared_int64_atomics = q_vk12.shader_shared_int64_atomics;

        let mut e_vk13 = vk::PhysicalDeviceVulkan13Features::default();
        e_vk13.synchronization2 = q_vk13.synchronization2;
        e_vk13.dynamic_rendering = q_vk13.dynamic_rendering;
        e_vk13.subgroup_size_control = q_vk13.subgroup_size_control;
        e_vk13.compute_full_subgroups = q_vk13.compute_full_subgroups;
        e_vk13.maintenance4 = q_vk13.maintenance4;
        e_vk13.shader_demote_to_helper_invocation = q_vk13.shader_demote_to_helper_invocation;
        e_vk13.shader_terminate_invocation = q_vk13.shader_terminate_invocation;
        e_vk13.pipeline_creation_cache_control = q_vk13.pipeline_creation_cache_control;
        e_vk13.inline_uniform_block = q_vk13.inline_uniform_block;

        let mut e_desc_buf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
        e_desc_buf.descriptor_buffer = q_desc_buf.descriptor_buffer;

        let mut e_mutable = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default();
        e_mutable.mutable_descriptor_type = q_mutable.mutable_descriptor_type;

        let mut e_gpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
        e_gpl.graphics_pipeline_library = q_gpl.graphics_pipeline_library;

        let mut e_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        e_mesh.task_shader = q_mesh.task_shader;
        e_mesh.mesh_shader = q_mesh.mesh_shader;

        let mut e_accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        e_accel.acceleration_structure = q_accel.acceleration_structure;
        e_accel.descriptor_binding_acceleration_structure_update_after_bind =
            q_accel.descriptor_binding_acceleration_structure_update_after_bind;

        let mut e_ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        e_ray_query.ray_query = q_ray_query.ray_query;

        let mut e_robust2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        e_robust2.null_descriptor = q_robust2.null_descriptor;
        e_robust2.robust_buffer_access2 = if robust_access {
            q_robust2.robust_buffer_access2
        } else {
            vk::FALSE
        };
        e_robust2.robust_image_access2 = if robust_access {
            q_robust2.robust_image_access2
        } else {
            vk::FALSE
        };

        let mut e_depth_clip = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
        e_depth_clip.depth_clip_enable = q_depth_clip.depth_clip_enable;

        let mut e_unused_att =
            vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default();
        e_unused_att.dynamic_rendering_unused_attachments =
            q_unused_att.dynamic_rendering_unused_attachments;

        let mut e_maint5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
        e_maint5.maintenance5 = q_maint5.maintenance5;

        let mut e_custom_border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
        e_custom_border.custom_border_colors = q_custom_border.custom_border_colors;
        e_custom_border.custom_border_color_without_format =
            q_custom_border.custom_border_color_without_format;

        let mut e_img2d3d = vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT::default();
        e_img2d3d.image2_d_view_of3_d = q_img2d3d.image2_d_view_of3_d;
        e_img2d3d.sampler2_d_view_of3_d = q_img2d3d.sampler2_d_view_of3_d;

        let mut e_img_sliced_3d = vk::PhysicalDeviceImageSlicedViewOf3DFeaturesEXT::default();
        e_img_sliced_3d.image_sliced_view_of3_d = q_img_sliced_3d.image_sliced_view_of3_d;

        let mut e_interlock = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
        e_interlock.fragment_shader_pixel_interlock = q_interlock.fragment_shader_pixel_interlock;
        e_interlock.fragment_shader_sample_interlock = q_interlock.fragment_shader_sample_interlock;

        let mut e_img_i64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        e_img_i64.shader_image_int64_atomics = q_img_i64.shader_image_int64_atomics;

        let mut e_bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        e_bary.fragment_shader_barycentric = q_bary.fragment_shader_barycentric;

        let mut e_present_id = vk::PhysicalDevicePresentIdFeaturesKHR::default();
        e_present_id.present_id = q_present_id.present_id;

        let mut e_present_wait = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
        e_present_wait.present_wait = q_present_wait.present_wait;

        let mut e_optical_flow = vk::PhysicalDeviceOpticalFlowFeaturesNV::default();
        e_optical_flow.optical_flow = q_optical_flow.optical_flow;

        let mut e_swap_maint1 = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default();
        e_swap_maint1.swapchain_maintenance1 = q_swap_maint1.swapchain_maintenance1;

        let mut e_vertex_divisor = vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR::default();
        e_vertex_divisor.vertex_attribute_instance_rate_divisor =
            q_vertex_divisor.vertex_attribute_instance_rate_divisor;
        e_vertex_divisor.vertex_attribute_instance_rate_zero_divisor =
            q_vertex_divisor.vertex_attribute_instance_rate_zero_divisor;

        let mut e_device_fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
        e_device_fault.device_fault = q_device_fault.device_fault;
        e_device_fault.device_fault_vendor_binary = q_device_fault.device_fault_vendor_binary;

        let eds3_env_on = parse_default_on_env(std::env::var("LARP_VK_EDS3").ok().as_deref());
        let eds3 = eds3_caps(
            has_eds3,
            &q_eds3,
            has_depth_clip && q_depth_clip.depth_clip_enable == vk::TRUE,
            eds3_env_on,
        );
        let mut e_eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
            .extended_dynamic_state3_depth_clip_enable(eds3.depth_clip)
            .extended_dynamic_state3_polygon_mode(eds3.polygon_mode);
        let smi_env_on = parse_default_on_env(std::env::var("LARP_VK_SMI").ok().as_deref());
        let has_smi = smi_enabled(
            has_smi_ext,
            q_smi.shader_module_identifier == vk::TRUE,
            e_vk13.pipeline_creation_cache_control == vk::TRUE,
            smi_env_on,
        );
        let mut e_smi =
            vk::PhysicalDeviceShaderModuleIdentifierFeaturesEXT::default().shader_module_identifier(true);
        if eds3.any() && !all_ext_names.contains(&vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME) {
            ext_ptrs.push(vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME.as_ptr());
        }
        if has_smi && !all_ext_names.contains(&vk::EXT_SHADER_MODULE_IDENTIFIER_NAME) {
            ext_ptrs.push(vk::EXT_SHADER_MODULE_IDENTIFIER_NAME.as_ptr());
        }
        let mesh_enabled = has_mesh_shader && e_mesh.mesh_shader == vk::TRUE;
        let accel_enabled = has_accel_struct && e_accel.acceleration_structure == vk::TRUE;
        let ray_query_enabled = has_ray_query && e_ray_query.ray_query == vk::TRUE;
        let gpl_enabled = has_gpl && e_gpl.graphics_pipeline_library == vk::TRUE;
        let desc_buf_available = has_descriptor_buffer && q_desc_buf.descriptor_buffer == vk::TRUE;
        let desc_buf_env = std::env::var("LARP_VK_DESC_BUFFER").ok();
        let want_db = parse_desc_buffer_env(desc_buf_env.as_deref());
        let desc_buf_mode = want_db && desc_buf_available;
        let desc_buf_status = desc_buffer_status(
            want_db,
            has_descriptor_buffer,
            q_desc_buf.descriptor_buffer == vk::TRUE,
        );
        if want_db && !desc_buf_mode {
            tracing::warn!(
                status = desc_buf_status,
                "LARP_VK_DESC_BUFFER requested but unavailable; using classic descriptor sets"
            );
        }
        if desc_buf_mode && !all_ext_names.contains(&vk::EXT_DESCRIPTOR_BUFFER_NAME) {
            ext_ptrs.push(vk::EXT_DESCRIPTOR_BUFFER_NAME.as_ptr());
        }
        let sparse_buf_enabled =
            e_core.sparse_binding == vk::TRUE && e_core.sparse_residency_buffer == vk::TRUE;
        let sparse_aliased_enabled =
            sparse_buf_enabled && e_core.sparse_residency_aliased == vk::TRUE;
        let depth_bounds_enabled = e_core.depth_bounds == vk::TRUE;
        let optical_flow_enabled = has_optical_flow && e_optical_flow.optical_flow == vk::TRUE;
        let present_wait_enabled = has_present_wait && e_present_wait.present_wait == vk::TRUE;
        let barycentric_enabled = has_barycentric && e_bary.fragment_shader_barycentric == vk::TRUE;
        let interlock_enabled = has_interlock
            && (e_interlock.fragment_shader_pixel_interlock == vk::TRUE
                || e_interlock.fragment_shader_sample_interlock == vk::TRUE);
        let image_int64_enabled =
            has_image_int64 && e_img_i64.shader_image_int64_atomics == vk::TRUE;
        let image_sliced_3d_enabled =
            has_image_sliced_3d && e_img_sliced_3d.image_sliced_view_of3_d == vk::TRUE;
        let robustness2_null_desc = has_robustness2 && e_robust2.null_descriptor == vk::TRUE;
        let robust_buf_enabled = e_core.robust_buffer_access == vk::TRUE;
        let robust_buf2_enabled = has_robustness2 && e_robust2.robust_buffer_access2 == vk::TRUE;
        let robust_img2_enabled = has_robustness2 && e_robust2.robust_image_access2 == vk::TRUE;
        let depth_clip_enabled = has_depth_clip && e_depth_clip.depth_clip_enable == vk::TRUE;
        let maintenance5_enabled = has_maintenance5 && e_maint5.maintenance5 == vk::TRUE;
        let maint8_env = std::env::var("LARP_VK_MAINT8").ok();
        let want_maint8 = parse_maint8_env(maint8_env.as_deref());
        let maintenance8_enabled = want_maint8 && has_maintenance8 && q_maint8.maintenance8 != 0;
        let mut e_maint8 = PhysicalDeviceMaintenance8FeaturesKHR {
            maintenance8: vk::TRUE,
            ..Default::default()
        };
        if maintenance8_enabled && !all_ext_names.contains(&KHR_MAINTENANCE8_NAME) {
            ext_ptrs.push(KHR_MAINTENANCE8_NAME.as_ptr());
        }
        let mut pb_props = PhysicalDevicePipelineBinaryPropertiesKHR::default();
        if has_pipeline_binary_ext {
            let mut pb_props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut pb_props);
            unsafe { vk_inst.get_physical_device_properties2(pdevice, &mut pb_props2) };
        }
        let pb_caps = PipelineBinaryCaps::from_props(&pb_props);
        let pb_env_on =
            parse_pipeline_binary_env(std::env::var("LARP_VK_PIPELINE_BINARY").ok().as_deref());
        let pb_plan = pipeline_binary_decision(
            pb_env_on,
            has_pipeline_binary_ext,
            q_pipeline_binary.pipeline_binaries == vk::TRUE,
            maintenance5_enabled,
            pb_caps,
        );
        let mut e_pipeline_binary_features = PhysicalDevicePipelineBinaryFeaturesKHR {
            pipeline_binaries: vk::TRUE,
            ..Default::default()
        };
        let mut e_pipeline_binary_cache_ctrl = DevicePipelineBinaryInternalCacheControlKHR {
            disable_internal_cache: vk::TRUE,
            ..Default::default()
        };
        if pb_plan.enable && !all_ext_names.contains(&KHR_PIPELINE_BINARY_NAME) {
            ext_ptrs.push(KHR_PIPELINE_BINARY_NAME.as_ptr());
        }
        let sampler_anisotropy_enabled = e_core.sampler_anisotropy == vk::TRUE;
        let sampler_filter_minmax_enabled = e_vk12.sampler_filter_minmax == vk::TRUE;
        let host_query_reset_enabled = e_vk12.host_query_reset == vk::TRUE;
        let swapchain_maint1_enabled =
            has_swapchain_maint1 && e_swap_maint1.swapchain_maintenance1 == vk::TRUE;
        let custom_border_enabled = has_custom_border
            && e_custom_border.custom_border_colors == vk::TRUE
            && e_custom_border.custom_border_color_without_format == vk::TRUE;
        let vertex_divisor_enabled =
            has_vertex_divisor && e_vertex_divisor.vertex_attribute_instance_rate_divisor == vk::TRUE;
        let update_unused_enabled =
            e_vk12.descriptor_binding_update_unused_while_pending == vk::TRUE;
        let accel_uab_enabled = accel_enabled
            && e_accel.descriptor_binding_acceleration_structure_update_after_bind == vk::TRUE;
        let device_fault_enabled = has_device_fault && e_device_fault.device_fault == vk::TRUE;

        let mut enabled_features2 = vk::PhysicalDeviceFeatures2::default()
            .features(e_core)
            .push_next(&mut e_vk11)
            .push_next(&mut e_vk12)
            .push_next(&mut e_vk13);
        if desc_buf_mode {
            enabled_features2 = enabled_features2.push_next(&mut e_desc_buf);
        }
        if has_mutable_desc {
            enabled_features2 = enabled_features2.push_next(&mut e_mutable);
        }
        if has_gpl {
            enabled_features2 = enabled_features2.push_next(&mut e_gpl);
        }
        if has_mesh_shader {
            enabled_features2 = enabled_features2.push_next(&mut e_mesh);
        }
        if has_accel_struct {
            enabled_features2 = enabled_features2.push_next(&mut e_accel);
        }
        if has_ray_query {
            enabled_features2 = enabled_features2.push_next(&mut e_ray_query);
        }
        if has_robustness2 {
            enabled_features2 = enabled_features2.push_next(&mut e_robust2);
        }
        if has_depth_clip {
            enabled_features2 = enabled_features2.push_next(&mut e_depth_clip);
        }
        if has_unused_attachments {
            enabled_features2 = enabled_features2.push_next(&mut e_unused_att);
        }
        if has_maintenance5 {
            enabled_features2 = enabled_features2.push_next(&mut e_maint5);
        }
        if has_custom_border {
            enabled_features2 = enabled_features2.push_next(&mut e_custom_border);
        }
        if has_image_2d_of_3d {
            enabled_features2 = enabled_features2.push_next(&mut e_img2d3d);
        }
        if has_image_sliced_3d {
            enabled_features2 = enabled_features2.push_next(&mut e_img_sliced_3d);
        }
        if has_interlock {
            enabled_features2 = enabled_features2.push_next(&mut e_interlock);
        }
        if has_image_int64 {
            enabled_features2 = enabled_features2.push_next(&mut e_img_i64);
        }
        if has_barycentric {
            enabled_features2 = enabled_features2.push_next(&mut e_bary);
        }
        if has_present_id {
            enabled_features2 = enabled_features2.push_next(&mut e_present_id);
        }
        if has_present_wait {
            enabled_features2 = enabled_features2.push_next(&mut e_present_wait);
        }
        if has_optical_flow {
            enabled_features2 = enabled_features2.push_next(&mut e_optical_flow);
        }
        if has_swapchain_maint1 {
            enabled_features2 = enabled_features2.push_next(&mut e_swap_maint1);
        }
        if has_vertex_divisor {
            enabled_features2 = enabled_features2.push_next(&mut e_vertex_divisor);
        }
        if has_device_fault {
            enabled_features2 = enabled_features2.push_next(&mut e_device_fault);
        }
        if eds3.any() {
            enabled_features2 = enabled_features2.push_next(&mut e_eds3);
        }
        if has_smi {
            enabled_features2 = enabled_features2.push_next(&mut e_smi);
        }

        let mut create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_infos)
            .enabled_extension_names(&ext_ptrs)
            .push_next(&mut enabled_features2);
        if maintenance8_enabled {
            create_info = create_info.push_next(&mut e_maint8);
        }
        if pb_plan.enable {
            create_info = create_info.push_next(&mut e_pipeline_binary_features);
        }
        if pb_plan.disable_internal_cache {
            create_info = create_info.push_next(&mut e_pipeline_binary_cache_ctrl);
        }

        let raw = unsafe { vk_inst.create_device(pdevice, &create_info, None) }
            .map_err(|e| vk_err("vkCreateDevice", e))?;
        let pipeline_binary = if pb_plan.enable {
            PipelineBinaryDevice::init(
                vk_inst,
                raw.handle(),
                pb_caps,
                pb_plan.disable_internal_cache,
            )
        } else {
            None
        };

        let graphics_queue = QueueSlot {
            family: gfx_family,
            index: 0,
            queue: Mutex::new(unsafe { raw.get_device_queue(gfx_family, 0) }),
        };
        let compute_queue = QueueSlot {
            family: compute_family,
            index: compute_index,
            queue: Mutex::new(unsafe { raw.get_device_queue(compute_family, compute_index) }),
        };
        let copy_queue = QueueSlot {
            family: copy_family,
            index: copy_index,
            queue: Mutex::new(unsafe { raw.get_device_queue(copy_family, copy_index) }),
        };
        let optical_flow_queue = optical_flow_family.map(|fam| QueueSlot {
            family: fam,
            index: 0,
            queue: Mutex::new(unsafe { raw.get_device_queue(fam, 0) }),
        });

        let mut desc_buf_props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut desc_idx_props = vk::PhysicalDeviceDescriptorIndexingProperties::default();
        let mut accel_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        let mut host_ptr_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut gpl_props = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut desc_idx_props);
        if desc_buf_available {
            props2 = props2.push_next(&mut desc_buf_props);
        }
        if accel_enabled {
            props2 = props2.push_next(&mut accel_props);
        }
        if has_external_memory_host {
            props2 = props2.push_next(&mut host_ptr_props);
        }
        if gpl_enabled {
            props2 = props2.push_next(&mut gpl_props);
        }
        unsafe { vk_inst.get_physical_device_properties2(pdevice, &mut props2) };
        let base_props = props2.properties;
        let gpl_fast_linking =
            gpl_enabled && gpl_props.graphics_pipeline_library_fast_linking == vk::TRUE;
        let gpl_independent_interpolation = gpl_enabled
            && gpl_props.graphics_pipeline_library_independent_interpolation_decoration
                == vk::TRUE;
        let gpl_lto = gpl_lto_enabled(
            gpl_enabled,
            parse_default_on_env(std::env::var("LARP_VK_GPL_LTO").ok().as_deref()),
        );

        let max_sampler_lod_bias = base_props.limits.max_sampler_lod_bias;
        let min_storage_buffer_offset_alignment =
            base_props.limits.min_storage_buffer_offset_alignment.max(1);
        let min_texel_buffer_offset_alignment =
            base_props.limits.min_texel_buffer_offset_alignment.max(1);
        let max_texel_buffer_elements = base_props.limits.max_texel_buffer_elements;
        let max_storage_buffer_range = u64::from(base_props.limits.max_storage_buffer_range);
        let per_stage_res = base_props.limits.max_per_stage_resources;
        let max_compute_work_group_count = base_props.limits.max_compute_work_group_count;
        let limits = base_props.limits;

        let is_lavapipe = base_props.device_type == vk::PhysicalDeviceType::CPU
            || instance
                .device_name
                .to_ascii_lowercase()
                .contains("llvmpipe");
        let min_imported_host_pointer_alignment = if has_external_memory_host {
            host_ptr_props.min_imported_host_pointer_alignment
        } else {
            0
        };
        let small_desc_space =
            desc_buf_available && desc_buf_props.descriptor_buffer_address_space_size < (256 << 20);
        let base_cap = if is_lavapipe || small_desc_space {
            MAX_VIEW_SLOTS_PORTABLE
        } else {
            MAX_VIEW_SLOTS_UNCAPPED
        };
        let max_update_after_bind_descriptors_in_all_pools =
            desc_idx_props.max_update_after_bind_descriptors_in_all_pools;
        // SAMPLED_IMAGE + UNIFORM_TEXEL_BUFFER and STORAGE_IMAGE + STORAGE_TEXEL_BUFFER share limits.
        let sampled_half = desc_idx_props
            .max_per_stage_descriptor_update_after_bind_sampled_images
            .min(desc_idx_props.max_descriptor_set_update_after_bind_sampled_images)
            / 2;
        let storage_half = desc_idx_props
            .max_per_stage_descriptor_update_after_bind_storage_images
            .min(desc_idx_props.max_descriptor_set_update_after_bind_storage_images)
            / 2;
        let ssbo_max = desc_idx_props
            .max_per_stage_descriptor_update_after_bind_storage_buffers
            .min(desc_idx_props.max_descriptor_set_update_after_bind_storage_buffers);
        // Descriptor-buffer layouts are not UAB, so the non-UAB per-stage/per-set limits apply.
        let (mut sampled_half, mut storage_half, mut ssbo_max) =
            (sampled_half, storage_half, ssbo_max);
        if desc_buf_mode {
            let [sampled, storage, ssbo] = non_uab_view_limits(&limits);
            sampled_half = min_nonzero_limit(sampled_half, &[sampled]);
            storage_half = min_nonzero_limit(storage_half, &[storage]);
            ssbo_max = min_nonzero_limit(ssbo_max, &[ssbo]);
        }
        let mut view_heap_limit = base_cap;
        if sampled_half > 0 {
            view_heap_limit = view_heap_limit.min(sampled_half);
        }
        if storage_half > 0 {
            view_heap_limit = view_heap_limit.min(storage_half);
        }
        if ssbo_max > 0 {
            view_heap_limit = view_heap_limit.min(ssbo_max);
        }
        let mut max_sampler_descriptors = desc_idx_props
            .max_per_stage_descriptor_update_after_bind_samplers
            .min(desc_idx_props.max_descriptor_set_update_after_bind_samplers);
        if desc_buf_mode {
            max_sampler_descriptors = min_nonzero_limit(
                max_sampler_descriptors,
                &[
                    limits.max_per_stage_descriptor_samplers,
                    limits.max_descriptor_set_samplers,
                ],
            );
        }
        let sampler_budget = if max_sampler_descriptors > 0 {
            larp_gpu_abi::MAX_SAMPLER_SLOTS.min(max_sampler_descriptors)
        } else {
            larp_gpu_abi::MAX_SAMPLER_SLOTS
        };
        if per_stage_res > sampler_budget {
            let binding_factor = if ray_query_enabled { 6 } else { 5 };
            let res_cap = (per_stage_res - sampler_budget) / binding_factor;
            if res_cap > 0 {
                view_heap_limit = view_heap_limit.min(res_cap);
            }
        }
        let max_accel_descriptors = if ray_query_enabled {
            let mut lim = accel_props
                .max_per_stage_descriptor_update_after_bind_acceleration_structures
                .min(accel_props.max_descriptor_set_update_after_bind_acceleration_structures);
            if desc_buf_mode {
                lim = min_nonzero_limit(
                    lim,
                    &[
                        accel_props.max_per_stage_descriptor_acceleration_structures,
                        accel_props.max_descriptor_set_acceleration_structures,
                    ],
                );
            }
            if lim > 0 { lim } else { view_heap_limit }
        } else {
            0
        };
        let view_heap_limit = view_heap_limit.max(1);

        let caps = DeviceCapabilities {
            shader_target: ShaderTarget::Spirv,
            mesh_shaders: mesh_enabled,
            depth_bounds: depth_bounds_enabled,
            raytracing_tier: if ray_query_enabled { 11 } else { 0 },
            tiled_resources_tier: if sparse_aliased_enabled {
                2
            } else if sparse_buf_enabled {
                1
            } else {
                0
            },
            relaxed_format_casting: true,
            byte_offset_views: true,
            max_wave_size: instance.subgroup_size,
            view_heap_limit,
            is_amd,
            is_nvidia,
            is_lavapipe,
            timestamp_period_ns: instance.timestamp_period_ns,
            supports_descriptor_buffer: desc_buf_mode,
            supports_hdr10: instance.has_swapchain_colorspace,
            supports_dlss: false,
            supports_dlss_fg: false,
            supports_low_latency: has_low_latency2,
            max_compute_work_group_count,
        };

        let ext_mesh_shader =
            mesh_enabled.then(|| ash::ext::mesh_shader::Device::new(vk_inst, &raw));
        let ext_accel_struct =
            accel_enabled.then(|| ash::khr::acceleration_structure::Device::new(vk_inst, &raw));
        let desc_buffer = desc_buf_mode.then(|| {
            DescBufferCaps::from_props(
                ash::ext::descriptor_buffer::Device::new(vk_inst, &raw),
                &desc_buf_props,
                robust_buf_enabled,
            )
        });
        let ext_swapchain = ash::khr::swapchain::Device::new(vk_inst, &raw);
        let ext_debug_utils = instance
            .debug_utils
            .is_some()
            .then(|| ash::ext::debug_utils::Device::new(vk_inst, &raw));
        let ext_calibrated_ts = has_calibrated_ts_ext
            .then(|| ash::ext::calibrated_timestamps::Device::new(vk_inst, &raw));
        let ext_calibrated_ts_khr = (!has_calibrated_ts_ext && has_calibrated_ts_khr)
            .then(|| ash::khr::calibrated_timestamps::Device::new(vk_inst, &raw));
        let ext_diag_checkpoints = has_diag_checkpoints
            .then(|| ash::nv::device_diagnostic_checkpoints::Device::new(vk_inst, &raw));
        let ext_device_fault =
            device_fault_enabled.then(|| ash::ext::device_fault::Device::new(vk_inst, &raw));
        let ext_external_memory_host = has_external_memory_host
            .then(|| ash::ext::external_memory_host::Device::new(vk_inst, &raw));
        if has_external_memory_host {
            tracing::info!(
                min_imported_host_pointer_alignment,
                "VK_EXT_external_memory_host enabled"
            );
        } else {
            tracing::info!("VK_EXT_external_memory_host absent; host-pointer import unavailable");
        }
        let ext_eds3 = eds3
            .any()
            .then(|| ash::ext::extended_dynamic_state3::Device::new(vk_inst, &raw));
        let ext_smi = has_smi
            .then(|| ash::ext::shader_module_identifier::Device::new(vk_inst, &raw));
        let pb_global_key = pipeline_binary
            .as_ref()
            .map(|pb| pb.global_key_hex().chars().take(16).collect::<String>())
            .unwrap_or_default();
        tracing::info!(
            eds3_depth_clip = eds3.depth_clip,
            eds3_polygon_mode = eds3.polygon_mode,
            smi = has_smi,
            gpl_fast_linking,
            gpl_independent_interpolation,
            gpl_lto,
            pipeline_binary = pipeline_binary.is_some(),
            pipeline_binary_env = pb_env_on,
            pipeline_binary_ext = has_pipeline_binary_ext,
            pipeline_binary_disable_internal_cache =
                pipeline_binary.as_ref().is_some_and(|pb| pb.internal_cache_disabled),
            pipeline_binary_internal_cache = pb_caps.internal_cache,
            pipeline_binary_internal_cache_control = pb_caps.internal_cache_control,
            pipeline_binary_prefers_internal_cache = pb_caps.prefers_internal_cache,
            pipeline_binary_precompiled_internal_cache = pb_caps.precompiled_internal_cache,
            pipeline_binary_compressed_data =
                pipeline_binary.as_ref().is_some_and(|pb| pb.caps.compressed_data),
            pipeline_binary_global_key = %pb_global_key,
            "Vulkan pipeline capability seam"
        );
        let diag = BreadcrumbTracker::new(vk_inst, pdevice, &raw);
        let busy_tracker = GpuBusyTracker::new();
        let va_tombs = crate::diag::VaTombstones::new(
            ext_device_fault.is_some() || crate::diag::breadcrumbs_enabled(),
        );

        let dedicated_copy_queue = copy_family != gfx_family;
        tracing::info!(
            dedicated_copy_queue,
            gfx_family,
            copy_family,
            copy_index,
            copy_queue_count,
            copy_sparse = copy_queue_supports_sparse,
            is_amd,
            "selected Vulkan copy queue"
        );
        tracing::info!(
            robust_access,
            robust_buffer_access = robust_buf_enabled,
            robust_buffer_access2 = robust_buf2_enabled,
            robust_image_access2 = robust_img2_enabled,
            null_descriptor = robustness2_null_desc,
            maintenance8 = maintenance8_enabled,
            descriptor_buffer = desc_buf_status,
            host_query_reset = host_query_reset_enabled,
            max_uab_descriptors = max_update_after_bind_descriptors_in_all_pools,
            max_compute_work_group_count = ?max_compute_work_group_count,
            "created Vulkan logical device"
        );

        Ok(Arc::new(Self {
            instance,
            raw,
            graphics_queue,
            compute_queue,
            copy_queue,
            optical_flow_queue,
            caps,
            ext_mesh_shader,
            ext_accel_struct,
            ext_swapchain,
            ext_debug_utils,
            ext_calibrated_ts,
            ext_calibrated_ts_khr,
            ext_diag_checkpoints,
            ext_device_fault,
            ext_external_memory_host,
            has_external_memory_host,
            min_imported_host_pointer_alignment,
            ext_eds3,
            eds3,
            ext_smi,
            gpl_fast_linking,
            gpl_lto,
            has_gpl: gpl_enabled,
            has_ray_query: ray_query_enabled,
            has_memory_budget,
            has_robustness2: robustness2_null_desc,
            has_depth_clip: depth_clip_enabled,
            has_maintenance5: maintenance5_enabled,
            has_maintenance8: maintenance8_enabled,
            has_custom_border: custom_border_enabled,
            has_sampler_anisotropy: sampler_anisotropy_enabled,
            has_sampler_filter_minmax: sampler_filter_minmax_enabled,
            has_host_query_reset: host_query_reset_enabled,
            has_swapchain_maint1: swapchain_maint1_enabled,
            has_vertex_attr_divisor: vertex_divisor_enabled,
            has_update_unused_while_pending: update_unused_enabled,
            has_accel_update_after_bind: accel_uab_enabled,
            has_low_latency2,
            has_optical_flow: optical_flow_enabled,
            has_present_wait: present_wait_enabled,
            has_barycentric: barycentric_enabled,
            has_interlock: interlock_enabled,
            has_image_int64: image_int64_enabled,
            has_image_sliced_view_3d: image_sliced_3d_enabled,
            has_sparse_buffer: sparse_buf_enabled,
            copy_queue_supports_sparse,
            max_sampler_lod_bias,
            min_storage_buffer_offset_alignment,
            min_texel_buffer_offset_alignment,
            max_texel_buffer_elements,
            max_storage_buffer_range,
            max_accel_descriptors,
            max_sampler_descriptors: sampler_budget,
            max_update_after_bind_descriptors_in_all_pools,
            desc_buffer,
            pipeline_binary,
            fences: HandleTable::new(),
            diag,
            busy_tracker,
            va_tombs,
            live_va: std::sync::OnceLock::new(),
            live_descriptors: std::sync::OnceLock::new(),        }))
    }
}

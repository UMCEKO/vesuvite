use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::sync::{Arc, Mutex};

use ash::vk;
use larp_gpu_abi::{
    BackendError, BackendResult, DeviceCapabilities, FenceHandle, MAX_VIEW_SLOTS_PORTABLE,
    MAX_VIEW_SLOTS_UNCAPPED, QueueKind, ShaderTarget,
};

use super::diag::{BreadcrumbTracker, GpuBusyTracker};
use super::handles::HandleTable;
use super::instance::VkInstance;

const KHR_MAINTENANCE8_NAME: &CStr = c"VK_KHR_maintenance8";
const STYPE_MAINTENANCE8_FEATURES_KHR: vk::StructureType = vk::StructureType::from_raw(1000574000);

#[allow(dead_code)]
#[repr(C)]
struct PhysicalDeviceMaintenance8FeaturesKHR {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    maintenance8: vk::Bool32,
}

impl Default for PhysicalDeviceMaintenance8FeaturesKHR {
    fn default() -> Self {
        Self {
            s_type: STYPE_MAINTENANCE8_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            maintenance8: vk::FALSE,
        }
    }
}

unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDeviceMaintenance8FeaturesKHR {}
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDeviceMaintenance8FeaturesKHR {}

pub struct QueueSlot {
    pub family: u32,
    pub index: u32,
    pub queue: Mutex<vk::Queue>,
}

pub struct VkDevice {
    pub instance: Arc<VkInstance>,
    pub raw: ash::Device,
    pub graphics_queue: QueueSlot,
    pub compute_queue: QueueSlot,
    pub copy_queue: QueueSlot,
    pub optical_flow_queue: Option<QueueSlot>,
    pub caps: DeviceCapabilities,
    pub ext_mesh_shader: Option<ash::ext::mesh_shader::Device>,
    pub ext_accel_struct: Option<ash::khr::acceleration_structure::Device>,
    pub ext_swapchain: ash::khr::swapchain::Device,
    pub ext_debug_utils: Option<ash::ext::debug_utils::Device>,
    pub ext_calibrated_ts: Option<ash::ext::calibrated_timestamps::Device>,
    pub ext_calibrated_ts_khr: Option<ash::khr::calibrated_timestamps::Device>,
    pub ext_diag_checkpoints: Option<ash::nv::device_diagnostic_checkpoints::Device>,
    pub ext_device_fault: Option<ash::ext::device_fault::Device>,
    pub has_gpl: bool,
    pub has_ray_query: bool,
    pub has_memory_budget: bool,
    pub has_robustness2: bool,
    pub has_depth_clip: bool,
    pub has_maintenance5: bool,
    pub has_maintenance8: bool,
    pub has_custom_border: bool,
    pub has_sampler_anisotropy: bool,
    pub has_sampler_filter_minmax: bool,
    pub has_host_query_reset: bool,
    pub has_swapchain_maint1: bool,
    pub has_vertex_attr_divisor: bool,
    pub has_update_unused_while_pending: bool,
    pub has_accel_update_after_bind: bool,
    pub has_low_latency2: bool,
    pub has_optical_flow: bool,
    pub has_present_wait: bool,
    pub has_barycentric: bool,
    pub has_interlock: bool,
    pub has_image_int64: bool,
    pub has_sparse_buffer: bool,
    pub copy_queue_supports_sparse: bool,
    pub max_sampler_lod_bias: f32,
    pub min_storage_buffer_offset_alignment: u64,
    pub min_texel_buffer_offset_alignment: u64,
    pub max_texel_buffer_elements: u32,
    pub max_storage_buffer_range: u64,
    pub max_accel_descriptors: u32,
    pub max_sampler_descriptors: u32,
    pub max_update_after_bind_descriptors_in_all_pools: u32,
    pub fences: HandleTable<vk::Semaphore>,
    pub diag: BreadcrumbTracker,
    pub busy_tracker: GpuBusyTracker,
}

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
        let has_custom_border = has_ext(&avail_exts, vk::EXT_CUSTOM_BORDER_COLOR_NAME);
        let has_image_2d_of_3d = has_ext(&avail_exts, vk::EXT_IMAGE_2D_VIEW_OF_3D_NAME);
        let has_interlock = has_ext(&avail_exts, vk::EXT_FRAGMENT_SHADER_INTERLOCK_NAME);
        let has_image_int64 = has_ext(&avail_exts, vk::EXT_SHADER_IMAGE_ATOMIC_INT64_NAME);
        let has_calibrated_ts_ext = has_ext(&avail_exts, vk::EXT_CALIBRATED_TIMESTAMPS_NAME);
        let has_calibrated_ts_khr = has_ext(&avail_exts, vk::KHR_CALIBRATED_TIMESTAMPS_NAME);
        let has_low_latency2 = has_ext(&avail_exts, vk::NV_LOW_LATENCY2_NAME);
        let has_optical_flow = has_ext(&avail_exts, vk::NV_OPTICAL_FLOW_NAME);
        let has_barycentric = has_ext(&avail_exts, vk::KHR_FRAGMENT_SHADER_BARYCENTRIC_NAME);
        let has_present_id = has_ext(&avail_exts, vk::KHR_PRESENT_ID_NAME);
        let has_present_wait = has_present_id && has_ext(&avail_exts, vk::KHR_PRESENT_WAIT_NAME);
        let has_swapchain_maint1 = has_ext(&avail_exts, vk::EXT_SWAPCHAIN_MAINTENANCE1_NAME);
        let has_diag_checkpoints = has_ext(&avail_exts, vk::NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_NAME);
        let has_device_fault = has_ext(&avail_exts, vk::EXT_DEVICE_FAULT_NAME);
        let has_vertex_divisor_khr = has_ext(&avail_exts, vk::KHR_VERTEX_ATTRIBUTE_DIVISOR_NAME);
        let has_vertex_divisor_ext = !has_vertex_divisor_khr
            && has_ext(&avail_exts, vk::EXT_VERTEX_ATTRIBUTE_DIVISOR_NAME);
        let has_vertex_divisor = has_vertex_divisor_khr || has_vertex_divisor_ext;

        let mut ext_names: Vec<&CStr> = vec![vk::KHR_SWAPCHAIN_NAME];
        let mut add_ext = |cond: bool, name: &'static CStr| {
            if cond && !ext_names.contains(&name) {
                ext_names.push(name);
            }
        };
        add_ext(has_descriptor_buffer, vk::EXT_DESCRIPTOR_BUFFER_NAME);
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
        let mut q_custom_border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
        let mut q_img2d3d = vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT::default();
        let mut q_interlock = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
        let mut q_img_i64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        let mut q_bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        let mut q_present_id = vk::PhysicalDevicePresentIdFeaturesKHR::default();
        let mut q_present_wait = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
        let mut q_optical_flow = vk::PhysicalDeviceOpticalFlowFeaturesNV::default();
        let mut q_swap_maint1 = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default();
        let mut q_vertex_divisor = vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR::default();
        let mut q_device_fault = vk::PhysicalDeviceFaultFeaturesEXT::default();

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
            if has_custom_border {
                q_features = q_features.push_next(&mut q_custom_border);
            }
            if has_image_2d_of_3d {
                q_features = q_features.push_next(&mut q_img2d3d);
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

        let mesh_enabled = has_mesh_shader && e_mesh.mesh_shader == vk::TRUE;
        let accel_enabled = has_accel_struct && e_accel.acceleration_structure == vk::TRUE;
        let ray_query_enabled = has_ray_query && e_ray_query.ray_query == vk::TRUE;
        let gpl_enabled = has_gpl && e_gpl.graphics_pipeline_library == vk::TRUE;
        let desc_buf_enabled = has_descriptor_buffer && e_desc_buf.descriptor_buffer == vk::TRUE;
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
        if has_descriptor_buffer {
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

        let mut create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_infos)
            .enabled_extension_names(&ext_ptrs)
            .push_next(&mut enabled_features2);
        if maintenance8_enabled {
            create_info = create_info.push_next(&mut e_maint8);
        }

        let raw = unsafe { vk_inst.create_device(pdevice, &create_info, None) }
            .map_err(|e| vk_err("vkCreateDevice", e))?;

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
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut desc_idx_props);
        if desc_buf_enabled {
            props2 = props2.push_next(&mut desc_buf_props);
        }
        if accel_enabled {
            props2 = props2.push_next(&mut accel_props);
        }
        unsafe { vk_inst.get_physical_device_properties2(pdevice, &mut props2) };

        let max_sampler_lod_bias = props2.properties.limits.max_sampler_lod_bias;
        let min_storage_buffer_offset_alignment = props2
            .properties
            .limits
            .min_storage_buffer_offset_alignment
            .max(1);
        let min_texel_buffer_offset_alignment = props2
            .properties
            .limits
            .min_texel_buffer_offset_alignment
            .max(1);
        let max_texel_buffer_elements = props2.properties.limits.max_texel_buffer_elements;
        let max_storage_buffer_range = u64::from(props2.properties.limits.max_storage_buffer_range);
        let per_stage_res = props2.properties.limits.max_per_stage_resources;
        let max_compute_work_group_count = props2.properties.limits.max_compute_work_group_count;

        let is_lavapipe = props2.properties.device_type == vk::PhysicalDeviceType::CPU
            || instance
                .device_name
                .to_ascii_lowercase()
                .contains("llvmpipe");
        let small_desc_space =
            desc_buf_enabled && desc_buf_props.descriptor_buffer_address_space_size < (256 << 20);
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
        let max_sampler_descriptors = desc_idx_props
            .max_per_stage_descriptor_update_after_bind_samplers
            .min(desc_idx_props.max_descriptor_set_update_after_bind_samplers);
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
            let lim = accel_props
                .max_per_stage_descriptor_update_after_bind_acceleration_structures
                .min(accel_props.max_descriptor_set_update_after_bind_acceleration_structures);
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
            supports_descriptor_buffer: desc_buf_enabled,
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
        let diag = BreadcrumbTracker::new(vk_inst, pdevice, &raw);
        let busy_tracker = GpuBusyTracker::new();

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
            fences: HandleTable::new(),
            diag,
            busy_tracker,
        }))
    }

    pub fn host_query_reset(&self) -> bool {
        self.has_host_query_reset
    }

    pub fn max_update_after_bind_descriptors(&self) -> u32 {
        self.max_update_after_bind_descriptors_in_all_pools
    }

    pub fn has_dedicated_copy_queue(&self) -> bool {
        self.copy_queue.family != self.graphics_queue.family
    }

    pub fn buffer_sharing_families(&self) -> Option<[u32; 2]> {
        self.has_dedicated_copy_queue()
            .then_some([self.graphics_queue.family, self.copy_queue.family])
    }

    pub fn queue(&self, kind: QueueKind) -> &QueueSlot {
        match kind {
            QueueKind::Graphics => &self.graphics_queue,
            QueueKind::Compute => {
                if self.compute_queue.family == self.graphics_queue.family
                    && self.compute_queue.index == self.graphics_queue.index
                {
                    &self.graphics_queue
                } else {
                    &self.compute_queue
                }
            }
            QueueKind::Copy => {
                if self.copy_queue.family == self.graphics_queue.family
                    && self.copy_queue.index == self.graphics_queue.index
                {
                    &self.graphics_queue
                } else if self.copy_queue.family == self.compute_queue.family
                    && self.copy_queue.index == self.compute_queue.index
                {
                    &self.compute_queue
                } else {
                    &self.copy_queue
                }
            }
        }
    }

    pub fn create_fence(&self, initial_value: u64) -> BackendResult<FenceHandle> {
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(initial_value);
        let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        let sem = unsafe { self.raw.create_semaphore(&create_info, None) }
            .map_err(|e| vk_err("vkCreateSemaphore", e))?;
        Ok(self.fences.insert(FenceHandle::from_parts, sem))
    }

    pub fn destroy_fence(&self, fence: FenceHandle) {
        if let Some(sem) = self.fences.remove(fence, |h| (h.index(), h.generation())) {
            unsafe { self.raw.destroy_semaphore(sem, None) };
        }
    }

    pub fn fence_semaphore(&self, fence: FenceHandle) -> Option<vk::Semaphore> {
        self.fences.get(fence, |h| (h.index(), h.generation()))
    }

    pub fn fence_value_raw(&self, fence: FenceHandle) -> Option<u64> {
        let sem = self.fence_semaphore(fence)?;
        unsafe { self.raw.get_semaphore_counter_value(sem) }.ok()
    }

    pub fn fence_completed_value(&self, fence: FenceHandle) -> u64 {
        let Some(val) = self.fence_value_raw(fence) else {
            return 0;
        };
        self.busy_tracker.on_fence_observed(fence, val);
        val
    }

    pub fn fence_wait_cpu(
        &self,
        fence: FenceHandle,
        value: u64,
        timeout_ns: u64,
    ) -> BackendResult<bool> {
        let sem = self
            .fence_semaphore(fence)
            .ok_or(BackendError::InvalidHandle("fence"))?;
        let sems = [sem];
        let vals = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        match unsafe { self.raw.wait_semaphores(&info, timeout_ns) } {
            Ok(()) => {
                self.busy_tracker.on_fence_observed(fence, value);
                Ok(true)
            }
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.diag.mark_device_lost();
                self.dump_gpu_hang_diagnostics();
                Err(vk_err("vkWaitSemaphores", vk::Result::ERROR_DEVICE_LOST))
            }
            Err(e) => Err(vk_err("vkWaitSemaphores", e)),
        }
    }

    pub fn queue_submit_raw(
        &self,
        kind: QueueKind,
        cmd_bufs: &[vk::CommandBuffer],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
        bin_waits: &[(vk::Semaphore, vk::PipelineStageFlags2)],
        bin_signals: &[vk::Semaphore],
    ) -> BackendResult<()> {
        const INLINE_SUBMIT: usize = 16;
        let wait_total = waits.len() + bin_waits.len();
        let mut wait_stack = [vk::SemaphoreSubmitInfo::default(); INLINE_SUBMIT];
        let mut wait_heap = Vec::new();
        let mut wait_len = 0usize;
        if wait_total > INLINE_SUBMIT {
            wait_heap.reserve(wait_total);
        }
        for &(fence, value) in waits {
            let sem = self
                .fence_semaphore(fence)
                .ok_or(BackendError::InvalidHandle("fence"))?;
            let info = vk::SemaphoreSubmitInfo::default()
                .semaphore(sem)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            if wait_total > INLINE_SUBMIT {
                wait_heap.push(info);
            } else {
                wait_stack[wait_len] = info;
                wait_len += 1;
            }
        }
        for &(sem, stage) in bin_waits {
            let info = vk::SemaphoreSubmitInfo::default()
                .semaphore(sem)
                .stage_mask(stage);
            if wait_total > INLINE_SUBMIT {
                wait_heap.push(info);
            } else {
                wait_stack[wait_len] = info;
                wait_len += 1;
            }
        }
        let wait_slice = if wait_total > INLINE_SUBMIT {
            wait_heap.as_slice()
        } else {
            &wait_stack[..wait_len]
        };

        let mut cmd_stack = [vk::CommandBufferSubmitInfo::default(); INLINE_SUBMIT];
        let mut cmd_heap = Vec::new();
        if cmd_bufs.len() > INLINE_SUBMIT {
            cmd_heap.reserve(cmd_bufs.len());
            for &cb in cmd_bufs {
                cmd_heap.push(vk::CommandBufferSubmitInfo::default().command_buffer(cb));
            }
        } else {
            for (i, &cb) in cmd_bufs.iter().enumerate() {
                cmd_stack[i] = vk::CommandBufferSubmitInfo::default().command_buffer(cb);
            }
        }
        let cmd_slice = if cmd_bufs.len() > INLINE_SUBMIT {
            cmd_heap.as_slice()
        } else {
            &cmd_stack[..cmd_bufs.len()]
        };

        let signal_total = signals.len() + bin_signals.len();
        let mut signal_stack = [vk::SemaphoreSubmitInfo::default(); INLINE_SUBMIT];
        let mut signal_heap = Vec::new();
        let mut signal_len = 0usize;
        if signal_total > INLINE_SUBMIT {
            signal_heap.reserve(signal_total);
        }
        for &(fence, value) in signals {
            let sem = self
                .fence_semaphore(fence)
                .ok_or(BackendError::InvalidHandle("fence"))?;
            let info = vk::SemaphoreSubmitInfo::default()
                .semaphore(sem)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            if signal_total > INLINE_SUBMIT {
                signal_heap.push(info);
            } else {
                signal_stack[signal_len] = info;
                signal_len += 1;
            }
        }
        for &sem in bin_signals {
            let info = vk::SemaphoreSubmitInfo::default()
                .semaphore(sem)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            if signal_total > INLINE_SUBMIT {
                signal_heap.push(info);
            } else {
                signal_stack[signal_len] = info;
                signal_len += 1;
            }
        }
        let signal_slice = if signal_total > INLINE_SUBMIT {
            signal_heap.as_slice()
        } else {
            &signal_stack[..signal_len]
        };

        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(wait_slice)
            .command_buffer_infos(cmd_slice)
            .signal_semaphore_infos(signal_slice);

        let slot = self.queue(kind);
        let res = {
            let guard = slot.queue.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { self.raw.queue_submit2(*guard, &[submit], vk::Fence::null()) }
        };
        match res {
            Ok(()) => {
                if !cmd_bufs.is_empty() {
                    self.busy_tracker.on_submit(kind, signals);
                    crate::prof::inc_submits(cmd_bufs.len() as u64);
                }
                Ok(())
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.diag.mark_device_lost();
                self.dump_gpu_hang_diagnostics();
                Err(vk_err("vkQueueSubmit2", vk::Result::ERROR_DEVICE_LOST))
            }
            Err(e) => Err(vk_err("vkQueueSubmit2", e)),
        }
    }

    pub fn queue_signal(
        &self,
        kind: QueueKind,
        fence: FenceHandle,
        value: u64,
    ) -> BackendResult<()> {
        self.queue_submit_raw(kind, &[], &[], &[(fence, value)], &[], &[])
    }

    pub fn queue_wait(&self, kind: QueueKind, fence: FenceHandle, value: u64) -> BackendResult<()> {
        self.queue_submit_raw(kind, &[], &[(fence, value)], &[], &[], &[])
    }

    pub fn format_supports_rt_uav(&self, vk_fmt: vk::Format) -> bool {
        if vk_fmt == vk::Format::UNDEFINED {
            return false;
        }
        let props = unsafe {
            self.instance
                .instance
                .get_physical_device_format_properties(self.instance.physical_device, vk_fmt)
        };
        props.optimal_tiling_features.contains(
            vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::STORAGE_IMAGE,
        )
    }

    pub fn format_supports_typed_uav_load(&self, vk_fmt: vk::Format) -> bool {
        if vk_fmt == vk::Format::UNDEFINED {
            return false;
        }
        let props = unsafe {
            self.instance
                .instance
                .get_physical_device_format_properties(self.instance.physical_device, vk_fmt)
        };
        props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
            || props
                .buffer_features
                .contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER)
    }

    pub fn set_debug_name(&self, obj_type: vk::ObjectType, handle: u64, name: &str) {
        let Some(du) = &self.ext_debug_utils else {
            return;
        };
        let Ok(cname) = CString::new(name) else {
            return;
        };
        let mut info = vk::DebugUtilsObjectNameInfoEXT::default().object_name(&cname);
        info.object_type = obj_type;
        info.object_handle = handle;
        let _ = unsafe { du.set_debug_utils_object_name(&info) };
    }

    pub fn emit_breadcrumb(&self, cmd: vk::CommandBuffer, in_rendering: bool, label: &str) {
        let id = self.diag.next_marker(label);
        if let Some(cp) = self.ext_diag_checkpoints.as_ref() {
            unsafe {
                cp.cmd_set_checkpoint(cmd, (id as usize) as *const std::ffi::c_void);
            }
        }
        // vkCmdFillBuffer is forbidden inside dynamic rendering.
        if !in_rendering {
            let buf = self.diag.buffer();
            if buf != vk::Buffer::null() {
                unsafe {
                    self.raw.cmd_fill_buffer(cmd, buf, 0, 4, id);
                }
            }
        }
    }

    pub fn dump_gpu_hang_diagnostics(&self) {
        let submit_seq = self.diag.last_submit_seq();
        let last_id = self.diag.last_marker_id();
        let last_label = self
            .diag
            .label_for(last_id)
            .unwrap_or_else(|| "<none>".to_string());
        let host_id = self.diag.read_host_marker();
        let host_label = self
            .diag
            .label_for(host_id)
            .unwrap_or_else(|| "<none>".to_string());
        tracing::error!(
            submit_seq,
            last_marker_id = last_id,
            last_marker_label = %last_label,
            host_marker_id = host_id,
            host_marker_label = %host_label,
            device_lost = self.diag.is_device_lost(),
            "vk gpu hang diagnostics"
        );
        if host_id > 0 && last_id > host_id {
            let end = last_id.min(host_id.saturating_add(8));
            for next_id in (host_id + 1)..=end {
                let next_label = self
                    .diag
                    .label_for(next_id)
                    .unwrap_or_else(|| "<unknown>".to_string());
                tracing::error!(
                    marker_id = next_id,
                    label = %next_label,
                    "vk diag pending marker after host breadcrumb"
                );
            }
        }
        if let Some(cp) = self.ext_diag_checkpoints.as_ref() {
            self.dump_queue_checkpoints(cp, "graphics", &self.graphics_queue);
            let compute_distinct = self.compute_queue.family != self.graphics_queue.family
                || self.compute_queue.index != self.graphics_queue.index;
            if compute_distinct {
                self.dump_queue_checkpoints(cp, "compute", &self.compute_queue);
            }
            let copy_distinct = (self.copy_queue.family != self.graphics_queue.family
                || self.copy_queue.index != self.graphics_queue.index)
                && (self.copy_queue.family != self.compute_queue.family
                    || self.copy_queue.index != self.compute_queue.index);
            if copy_distinct {
                self.dump_queue_checkpoints(cp, "copy", &self.copy_queue);
            }
        }
        if self.diag.is_device_lost()
            && let Some(fault) = self.ext_device_fault.as_ref()
        {
            self.dump_device_fault_info(fault);
        }
    }

    fn dump_queue_checkpoints(
        &self,
        cp: &ash::nv::device_diagnostic_checkpoints::Device,
        queue_name: &str,
        slot: &QueueSlot,
    ) {
        let guard = slot.queue.lock().unwrap_or_else(|e| e.into_inner());
        let len = unsafe { cp.get_queue_checkpoint_data_len(*guard) };
        if len == 0 {
            return;
        }
        let mut data = vec![vk::CheckpointDataNV::default(); len];
        let mut count = len as u32;
        unsafe {
            (cp.fp().get_queue_checkpoint_data_nv)(*guard, &mut count, data.as_mut_ptr());
        }
        drop(guard);
        data.truncate(count as usize);
        for entry in &data {
            let id = entry.p_checkpoint_marker as usize as u32;
            let label = self
                .diag
                .label_for(id)
                .unwrap_or_else(|| "<unknown>".to_string());
            tracing::error!(
                queue = queue_name,
                stage = ?entry.stage,
                marker_id = id,
                label = %label,
                "vk diag checkpoint"
            );
        }
    }

    fn dump_device_fault_info(&self, fault: &ash::ext::device_fault::Device) {
        let mut counts = vk::DeviceFaultCountsEXT::default();
        let res = unsafe {
            (fault.fp().get_device_fault_info_ext)(
                fault.device(),
                &mut counts,
                std::ptr::null_mut(),
            )
        };
        if res != vk::Result::SUCCESS && res != vk::Result::INCOMPLETE {
            tracing::error!(result = ?res, "vkGetDeviceFaultInfoEXT count query failed");
            return;
        }
        let mut addrs = vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
        let mut vendors = vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
        let mut binary = vec![0u8; counts.vendor_binary_size as usize];
        let mut info = vk::DeviceFaultInfoEXT::default();
        if !addrs.is_empty() {
            info.p_address_infos = addrs.as_mut_ptr();
        }
        if !vendors.is_empty() {
            info.p_vendor_infos = vendors.as_mut_ptr();
        }
        if !binary.is_empty() {
            info.p_vendor_binary_data = binary.as_mut_ptr().cast();
        }
        let res2 = unsafe {
            (fault.fp().get_device_fault_info_ext)(fault.device(), &mut counts, &mut info)
        };
        if res2 != vk::Result::SUCCESS && res2 != vk::Result::INCOMPLETE {
            tracing::error!(result = ?res2, "vkGetDeviceFaultInfoEXT query failed");
            return;
        }
        let desc = info
            .description_as_c_str()
            .ok()
            .and_then(|s| s.to_str().ok())
            .unwrap_or("<non-utf8>");
        tracing::error!(
            description = %desc,
            address_count = counts.address_info_count,
            vendor_count = counts.vendor_info_count,
            vendor_binary_bytes = counts.vendor_binary_size,
            "vk EXT_device_fault summary"
        );
        for v in &vendors[..(counts.vendor_info_count as usize).min(vendors.len())] {
            let vdesc = v
                .description_as_c_str()
                .ok()
                .and_then(|s| s.to_str().ok())
                .unwrap_or("<non-utf8>");
            tracing::error!(
                description = %vdesc,
                vendor_fault_code = v.vendor_fault_code,
                vendor_fault_data = v.vendor_fault_data,
                "vk EXT_device_fault vendor info"
            );
        }
        for a in &addrs[..(counts.address_info_count as usize).min(addrs.len())] {
            tracing::error!(
                address_type = ?a.address_type,
                reported_address = format_args!("{:#018x}", a.reported_address),
                address_precision = a.address_precision,
                "vk EXT_device_fault address"
            );
        }
    }

    pub fn gpu_busy_percent_and_reset(&self) -> Option<f32> {
        for fence in self.busy_tracker.pending_fences() {
            let _ = self.fence_completed_value(fence);
        }
        self.busy_tracker.take_percent_and_reset()
    }

    pub fn wait_idle(&self) {
        let _g = self
            .graphics_queue
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _c = self
            .compute_queue
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _cp = self
            .copy_queue
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _of = self
            .optical_flow_queue
            .as_ref()
            .map(|q| q.queue.lock().unwrap_or_else(|e| e.into_inner()));
        let _ = unsafe { self.raw.device_wait_idle() };
        self.busy_tracker.on_wait_idle();
    }
}

impl Drop for VkDevice {
    fn drop(&mut self) {
        let _ = unsafe { self.raw.device_wait_idle() };
        self.diag.destroy(&self.raw);
        for sem in self.fences.drain_all() {
            unsafe { self.raw.destroy_semaphore(sem, None) };
        }
        unsafe { self.raw.destroy_device(None) };
    }
}

fn pick_graphics_family(families: &[vk::QueueFamilyProperties]) -> Option<u32> {
    let full = vk::QueueFlags::GRAPHICS
        | vk::QueueFlags::COMPUTE
        | vk::QueueFlags::TRANSFER
        | vk::QueueFlags::SPARSE_BINDING;
    if let Some((i, _)) = families
        .iter()
        .enumerate()
        .find(|(_, f)| f.queue_count > 0 && f.queue_flags.contains(full))
    {
        return Some(i as u32);
    }
    let basic = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
    if let Some((i, _)) = families
        .iter()
        .enumerate()
        .find(|(_, f)| f.queue_count > 0 && f.queue_flags.contains(basic))
    {
        return Some(i as u32);
    }
    families
        .iter()
        .enumerate()
        .find(|(_, f)| f.queue_count > 0 && f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .map(|(i, _)| i as u32)
}

fn pick_dedicated_transfer_family(families: &[vk::QueueFamilyProperties]) -> Option<u32> {
    let special = vk::QueueFlags::OPTICAL_FLOW_NV
        | vk::QueueFlags::VIDEO_DECODE_KHR
        | vk::QueueFlags::VIDEO_ENCODE_KHR;
    let pure_sparse = families.iter().enumerate().find(|(_, f)| {
        f.queue_count > 0
            && f.queue_flags
                .contains(vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING)
            && !f
                .queue_flags
                .intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | special)
    });
    if let Some((i, _)) = pure_sparse {
        return Some(i as u32);
    }
    let pure = families.iter().enumerate().find(|(_, f)| {
        f.queue_count > 0
            && f.queue_flags.contains(vk::QueueFlags::TRANSFER)
            && !f
                .queue_flags
                .intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | special)
    });
    if let Some((i, _)) = pure {
        return Some(i as u32);
    }
    families
        .iter()
        .enumerate()
        .find(|(_, f)| {
            f.queue_count > 0
                && f.queue_flags.contains(vk::QueueFlags::TRANSFER)
                && !f.queue_flags.intersects(vk::QueueFlags::GRAPHICS | special)
        })
        .map(|(i, _)| i as u32)
}

fn allow_dedicated_copy_queue(is_amd: bool, env_val: Option<&str>) -> bool {
    if is_amd {
        return false;
    }
    if let Some(v) = env_val {
        let t = v.trim();
        if t == "0"
            || t.eq_ignore_ascii_case("false")
            || t.eq_ignore_ascii_case("off")
            || t.eq_ignore_ascii_case("no")
        {
            return false;
        }
    }
    true
}

fn pick_copy_queue(
    families: &[vk::QueueFamilyProperties],
    gfx_family: u32,
    is_amd: bool,
    env_override: Option<&str>,
) -> (u32, u32) {
    if allow_dedicated_copy_queue(is_amd, env_override)
        && let Some(fam) = pick_dedicated_transfer_family(families)
    {
        return (fam, 0);
    }
    let gfx_count = families[gfx_family as usize].queue_count;
    if gfx_count >= 3 {
        (gfx_family, 2)
    } else if gfx_count >= 2 {
        (gfx_family, 1)
    } else {
        (gfx_family, 0)
    }
}

fn pick_optical_flow_family(families: &[vk::QueueFamilyProperties]) -> Option<u32> {
    families
        .iter()
        .enumerate()
        .find(|(_, f)| f.queue_count > 0 && f.queue_flags.contains(vk::QueueFlags::OPTICAL_FLOW_NV))
        .map(|(i, _)| i as u32)
}

fn has_ext(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter()
        .any(|e| e.extension_name_as_c_str().ok() == Some(name))
}

fn parse_maint8_env(val: Option<&str>) -> bool {
    let Some(v) = val else {
        return true;
    };
    let t = v.trim();
    !(t == "0"
        || t.eq_ignore_ascii_case("false")
        || t.eq_ignore_ascii_case("off")
        || t.eq_ignore_ascii_case("no"))
}

fn vk_err(op: &str, err: vk::Result) -> BackendError {
    match err {
        vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
            BackendError::OutOfMemory(format!("{op}: {err:?}"))
        }
        vk::Result::ERROR_DEVICE_LOST => BackendError::DeviceLost(format!("{op}: {err:?}")),
        _ => BackendError::Driver {
            code: err.as_raw() as i64,
            message: format!("{op}: {err:?}"),
        },
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::{allow_dedicated_copy_queue, parse_maint8_env, pick_copy_queue};

    fn make_family(flags: vk::QueueFlags, queue_count: u32) -> vk::QueueFamilyProperties {
        vk::QueueFamilyProperties::default()
            .queue_flags(flags)
            .queue_count(queue_count)
    }

    #[test]
    fn maint8_env_defaults_on_and_honors_opt_out() {
        assert!(parse_maint8_env(None));
        assert!(parse_maint8_env(Some("")));
        assert!(parse_maint8_env(Some("1")));
        assert!(parse_maint8_env(Some(" 1 ")));
        assert!(parse_maint8_env(Some("true")));
        assert!(parse_maint8_env(Some("TRUE")));
        assert!(parse_maint8_env(Some("on")));
        assert!(parse_maint8_env(Some("yes")));
        assert!(!parse_maint8_env(Some("0")));
        assert!(!parse_maint8_env(Some(" 0 ")));
        assert!(!parse_maint8_env(Some("false")));
        assert!(!parse_maint8_env(Some("FALSE")));
        assert!(!parse_maint8_env(Some("off")));
        assert!(!parse_maint8_env(Some("OFF")));
        assert!(!parse_maint8_env(Some("no")));
        assert!(!parse_maint8_env(Some("NO")));
    }

    #[test]
    fn copy_queue_prefers_pure_transfer_and_gates_off_amd_and_env() {
        let gfx = vk::QueueFlags::GRAPHICS
            | vk::QueueFlags::COMPUTE
            | vk::QueueFlags::TRANSFER
            | vk::QueueFlags::SPARSE_BINDING;
        let compute_xfer = vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
        let pure_xfer = vk::QueueFlags::TRANSFER;
        let pure_xfer_sparse = vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING;

        let nvidia_like = [
            make_family(gfx, 16),
            make_family(compute_xfer, 8),
            make_family(pure_xfer, 1),
            make_family(pure_xfer_sparse, 2),
        ];
        assert_eq!(pick_copy_queue(&nvidia_like, 0, false, None), (3, 0));
        assert_eq!(pick_copy_queue(&nvidia_like, 0, false, Some("1")), (3, 0));
        assert_eq!(pick_copy_queue(&nvidia_like, 0, true, None), (0, 2));
        assert_eq!(pick_copy_queue(&nvidia_like, 0, true, Some("1")), (0, 2));
        assert_eq!(pick_copy_queue(&nvidia_like, 0, false, Some("0")), (0, 2));
        assert_eq!(
            pick_copy_queue(&nvidia_like, 0, false, Some("false")),
            (0, 2)
        );
        assert_eq!(pick_copy_queue(&nvidia_like, 0, false, Some("OFF")), (0, 2));

        let no_sparse_pure = [
            make_family(gfx, 4),
            make_family(compute_xfer, 4),
            make_family(pure_xfer, 2),
        ];
        assert_eq!(pick_copy_queue(&no_sparse_pure, 0, false, None), (2, 0));

        let compute_fallback = [make_family(gfx, 4), make_family(compute_xfer, 4)];
        assert_eq!(pick_copy_queue(&compute_fallback, 0, false, None), (1, 0));

        let single_family = [make_family(gfx, 2)];
        assert_eq!(pick_copy_queue(&single_family, 0, false, None), (0, 1));
        let single_queue = [make_family(gfx, 1)];
        assert_eq!(pick_copy_queue(&single_queue, 0, false, None), (0, 0));

        let optical_and_video = [
            make_family(gfx, 4),
            make_family(pure_xfer_sparse | vk::QueueFlags::OPTICAL_FLOW_NV, 1),
            make_family(pure_xfer | vk::QueueFlags::VIDEO_DECODE_KHR, 1),
            make_family(compute_xfer | vk::QueueFlags::VIDEO_ENCODE_KHR, 1),
            make_family(pure_xfer, 2),
        ];
        assert_eq!(pick_copy_queue(&optical_and_video, 0, false, None), (4, 0));

        let only_special_transfer = [
            make_family(gfx, 4),
            make_family(pure_xfer | vk::QueueFlags::OPTICAL_FLOW_NV, 1),
            make_family(pure_xfer | vk::QueueFlags::VIDEO_DECODE_KHR, 1),
            make_family(pure_xfer | vk::QueueFlags::VIDEO_ENCODE_KHR, 1),
        ];
        assert_eq!(
            pick_copy_queue(&only_special_transfer, 0, false, None),
            (0, 2)
        );

        assert!(allow_dedicated_copy_queue(false, None));
        assert!(!allow_dedicated_copy_queue(true, None));
        assert!(!allow_dedicated_copy_queue(false, Some("no")));
    }
}

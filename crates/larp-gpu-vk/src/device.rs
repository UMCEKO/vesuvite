use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::sync::{Arc, Mutex};

use ash::vk::{self, Handle as _};
use larp_gpu_abi::{
    BackendError, BackendResult, DeviceCapabilities, FenceHandle, MAX_VIEW_SLOTS_PORTABLE,
    MAX_VIEW_SLOTS_UNCAPPED, QueueKind, ShaderTarget,
};

use super::diag::{BreadcrumbTracker, GpuBusyTracker};
use super::handles::HandleTable;
use super::instance::VkInstance;

mod accessors;
mod creation;
mod hang_bound;
mod hang_dump;
mod hang_fault;
mod hang_submits;
mod helpers;
pub(crate) mod pipeline_binary;
#[cfg(test)]
mod tests;

use helpers::*;
use pipeline_binary::{
    DevicePipelineBinaryInternalCacheControlKHR, KHR_PIPELINE_BINARY_NAME,
    PhysicalDevicePipelineBinaryFeaturesKHR, PhysicalDevicePipelineBinaryPropertiesKHR,
    PipelineBinaryCaps, PipelineBinaryDevice,
};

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

pub use helpers::parse_desc_buffer_env;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DescSizes {
    pub sampler: usize,
    pub sampled_image: usize,
    pub storage_image: usize,
    pub uniform_texel: usize,
    pub storage_texel: usize,
    pub storage_buffer: usize,
    pub accel: usize,
}

// Descriptor byte sizes; the robust_* variants apply when robustBufferAccess is enabled.
pub fn desc_sizes_from_props(
    props: &vk::PhysicalDeviceDescriptorBufferPropertiesEXT,
    robust: bool,
) -> DescSizes {
    let pick = |plain: usize, robust_size: usize| if robust { robust_size } else { plain };
    DescSizes {
        sampler: props.sampler_descriptor_size,
        sampled_image: props.sampled_image_descriptor_size,
        storage_image: props.storage_image_descriptor_size,
        uniform_texel: pick(
            props.uniform_texel_buffer_descriptor_size,
            props.robust_uniform_texel_buffer_descriptor_size,
        ),
        storage_texel: pick(
            props.storage_texel_buffer_descriptor_size,
            props.robust_storage_texel_buffer_descriptor_size,
        ),
        storage_buffer: pick(
            props.storage_buffer_descriptor_size,
            props.robust_storage_buffer_descriptor_size,
        ),
        accel: props.acceleration_structure_descriptor_size,
    }
}

// Smallest non-zero value of `base` and `limits`; zero means "not reported", and 0 comes back when nothing is reported.
pub(crate) fn min_nonzero_limit(base: u32, limits: &[u32]) -> u32 {
    std::iter::once(base)
        .chain(limits.iter().copied())
        .filter(|&l| l > 0)
        .min()
        .unwrap_or(0)
}

pub(crate) fn desc_buffer_status(
    want: bool,
    has_extension: bool,
    has_feature: bool,
) -> &'static str {
    match (want, has_extension, has_feature) {
        (false, ..) => "off(LARP_VK_DESC_BUFFER not enabled)",
        (true, false, _) => "off(VK_EXT_descriptor_buffer missing)",
        (true, true, false) => "off(descriptorBuffer feature unsupported)",
        (true, true, true) => "on",
    }
}

pub struct DescBufferCaps {
    pub ext: ash::ext::descriptor_buffer::Device,
    pub offset_alignment: u64,
    pub max_resource_range: u64,
    pub max_sampler_range: u64,
    pub resource_space: u64,
    pub sampler_space: u64,
    pub combined_space: u64,
    pub max_bindings: u32,
    pub max_embedded_sampler_bindings: u32,
    pub max_embedded_samplers: u32,
    pub sizes: DescSizes,
}

impl DescBufferCaps {
    pub(crate) fn from_props(
        ext: ash::ext::descriptor_buffer::Device,
        props: &vk::PhysicalDeviceDescriptorBufferPropertiesEXT,
        robust: bool,
    ) -> Self {
        Self {
            ext,
            offset_alignment: props.descriptor_buffer_offset_alignment,
            max_resource_range: props.max_resource_descriptor_buffer_range,
            max_sampler_range: props.max_sampler_descriptor_buffer_range,
            resource_space: props.resource_descriptor_buffer_address_space_size,
            sampler_space: props.sampler_descriptor_buffer_address_space_size,
            combined_space: props.descriptor_buffer_address_space_size,
            max_bindings: props.max_descriptor_buffer_bindings,
            max_embedded_sampler_bindings: props.max_embedded_immutable_sampler_bindings,
            max_embedded_samplers: props.max_embedded_immutable_samplers,
            sizes: desc_sizes_from_props(props, robust),
        }
    }
}

// Non-UAB [sampled-image/2, storage-image/2, storage-buffer] caps; 0 means unreported.
pub(crate) fn non_uab_view_limits(limits: &vk::PhysicalDeviceLimits) -> [u32; 3] {
    [
        limits
            .max_per_stage_descriptor_sampled_images
            .min(limits.max_descriptor_set_sampled_images)
            / 2,
        limits
            .max_per_stage_descriptor_storage_images
            .min(limits.max_descriptor_set_storage_images)
            / 2,
        limits
            .max_per_stage_descriptor_storage_buffers
            .min(limits.max_descriptor_set_storage_buffers),
    ]
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Eds3Caps {
    pub depth_clip: bool,
    pub polygon_mode: bool,
}

impl Eds3Caps {
    pub const fn any(self) -> bool {
        self.depth_clip || self.polygon_mode
    }
}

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
    pub(crate) ext_external_memory_host: Option<ash::ext::external_memory_host::Device>,
    pub(crate) has_external_memory_host: bool,
    pub(crate) min_imported_host_pointer_alignment: u64,
    pub ext_eds3: Option<ash::ext::extended_dynamic_state3::Device>,
    pub eds3: Eds3Caps,
    pub ext_smi: Option<ash::ext::shader_module_identifier::Device>,
    pub gpl_fast_linking: bool,
    pub gpl_lto: bool,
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
    pub has_image_sliced_view_3d: bool,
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
    pub desc_buffer: Option<DescBufferCaps>,
    pub(crate) pipeline_binary: Option<PipelineBinaryDevice>,
    pub fences: HandleTable<vk::Semaphore>,
    pub diag: BreadcrumbTracker,
    pub busy_tracker: GpuBusyTracker,
    pub va_tombs: crate::diag::VaTombstones,
    pub(crate) live_va: std::sync::OnceLock<std::sync::Weak<crate::resource::ResourceStore>>,
    pub(crate) live_descriptors: std::sync::OnceLock<std::sync::Weak<crate::descriptors::DescriptorManager>>,}

impl VkDevice {
    pub fn uses_descriptor_buffer(&self) -> bool {
        self.desc_buffer.is_some()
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

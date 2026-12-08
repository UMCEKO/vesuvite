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
mod helpers;
#[cfg(test)]
mod tests;

use helpers::*;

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
    pub(crate) ext_external_memory_host: Option<ash::ext::external_memory_host::Device>,
    pub(crate) has_external_memory_host: bool,
    pub(crate) min_imported_host_pointer_alignment: u64,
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

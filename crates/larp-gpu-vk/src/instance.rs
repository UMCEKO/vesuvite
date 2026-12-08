use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_void};
use std::sync::{Arc, Mutex};

use ash::vk;
use larp_gpu_abi::{BackendError, BackendResult};

const MAX_RECENT_DEBUG_MESSAGES: usize = 64;

#[derive(Clone, Copy, Debug)]
pub enum WindowSurfaceDesc {
    Wayland {
        display: *mut c_void,
        surface: *mut c_void,
    },
    Xcb {
        connection: *mut c_void,
        window: u32,
    },
    SurfaceFactory(fn(u64) -> Option<u64>),
    Headless,
}

unsafe impl Send for WindowSurfaceDesc {}
unsafe impl Sync for WindowSurfaceDesc {}

pub struct VkInstance {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub pipeline_cache_uuid: [u8; 16],
    pub driver_id: vk::DriverId,
    pub is_nvidia_proprietary: bool,
    pub pipeline_creation_cache_control: bool,
    pub subgroup_size: u32,
    pub timestamp_period_ns: f32,
    pub debug_utils: Option<ash::ext::debug_utils::Instance>,
    pub surface_loader: ash::khr::surface::Instance,
    pub has_wayland: bool,
    pub has_xcb: bool,
    pub has_headless: bool,
    pub has_swapchain_colorspace: bool,
    pub has_surface_maintenance1: bool,
    debug_messenger: Option<vk::DebugUtilsMessengerEXT>,
    recent_debug_messages: Arc<Mutex<VecDeque<String>>>,
}

impl VkInstance {
    pub fn new(extra_instance_exts: &[CString]) -> BackendResult<Arc<Self>> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| BackendError::Other(format!("failed to load Vulkan loader: {e}")))?;

        let avail_exts = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(|e| vk_err("vkEnumerateInstanceExtensionProperties", e))?;
        let avail_layers = unsafe { entry.enumerate_instance_layer_properties() }
            .map_err(|e| vk_err("vkEnumerateInstanceLayerProperties", e))?;

        let vk_debug = env_flag("LARP_VK_DEBUG");
        let vk_gbv = env_flag("LARP_VK_GBV");
        let want_debug_utils = vk_debug || env_flag("LARP_NAMES");

        let mut ext_names: Vec<&CStr> = Vec::new();
        let mut push_ext = |name: &'static CStr| {
            if has_ext(&avail_exts, name) && !ext_names.contains(&name) {
                ext_names.push(name);
                true
            } else {
                false
            }
        };

        let _ = push_ext(vk::KHR_SURFACE_NAME);
        let has_wayland = push_ext(vk::KHR_WAYLAND_SURFACE_NAME);
        let has_xcb = push_ext(vk::KHR_XCB_SURFACE_NAME);
        let _ = push_ext(vk::KHR_XLIB_SURFACE_NAME);
        let has_headless = push_ext(vk::EXT_HEADLESS_SURFACE_NAME);
        let has_swapchain_colorspace = push_ext(vk::EXT_SWAPCHAIN_COLORSPACE_NAME);
        let has_surface_caps2 = push_ext(vk::KHR_GET_SURFACE_CAPABILITIES2_NAME);
        let has_surface_maintenance1 =
            has_surface_caps2 && push_ext(vk::EXT_SURFACE_MAINTENANCE1_NAME);
        let enable_debug_utils = want_debug_utils && push_ext(vk::EXT_DEBUG_UTILS_NAME);

        let mut all_ext_names: Vec<&CStr> = ext_names.clone();
        for ext in extra_instance_exts {
            let cs = ext.as_c_str();
            if has_ext(&avail_exts, cs) && !all_ext_names.contains(&cs) {
                all_ext_names.push(cs);
            }
        }
        let ext_ptrs: Vec<*const std::ffi::c_char> =
            all_ext_names.iter().map(|s| s.as_ptr()).collect();

        let mut layer_ptrs: Vec<*const std::ffi::c_char> = Vec::new();
        let validation_layer = c"VK_LAYER_KHRONOS_validation";
        let validation_enabled = vk_debug && has_layer(&avail_layers, validation_layer);
        if validation_enabled {
            layer_ptrs.push(validation_layer.as_ptr());
        } else if vk_debug {
            tracing::warn!("LARP_VK_DEBUG=1 requested but VK_LAYER_KHRONOS_validation is absent");
        }

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"larp")
            .engine_name(c"larp-gpu-vk")
            .api_version(vk::API_VERSION_1_3);

        let gbv_enables = [
            vk::ValidationFeatureEnableEXT::GPU_ASSISTED,
            vk::ValidationFeatureEnableEXT::GPU_ASSISTED_RESERVE_BINDING_SLOT,
        ];
        let mut val_features =
            vk::ValidationFeaturesEXT::default().enabled_validation_features(&gbv_enables);

        let mut create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&ext_ptrs)
            .enabled_layer_names(&layer_ptrs);
        if validation_enabled && vk_gbv {
            create_info = create_info.push_next(&mut val_features);
        }

        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| vk_err("vkCreateInstance", e))?;
        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);

        let recent_debug_messages = Arc::new(Mutex::new(VecDeque::with_capacity(
            MAX_RECENT_DEBUG_MESSAGES,
        )));
        let (debug_utils, debug_messenger) = if enable_debug_utils {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let mut severity = vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING;
            if vk_debug {
                severity |= vk::DebugUtilsMessageSeverityFlagsEXT::INFO;
            }
            // Heap address inside Arc stays pinned until Drop destroys the messenger first.
            let user_data = Arc::as_ptr(&recent_debug_messages) as *mut c_void;
            let messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(severity)
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(debug_callback))
                .user_data(user_data);
            let messenger = unsafe { loader.create_debug_utils_messenger(&messenger_info, None) }
                .map_err(|e| vk_err("vkCreateDebugUtilsMessengerEXT", e))?;
            (Some(loader), Some(messenger))
        } else {
            (None, None)
        };

        let picked = pick_physical_device(&instance)?;
        tracing::info!(
            device = %picked.device_name,
            vendor = format_args!("{:#06x}", picked.vendor_id),
            device_id = format_args!("{:#06x}", picked.device_id),
            subgroup_size = picked.subgroup_size,
            timestamp_period_ns = picked.timestamp_period_ns,
            "selected Vulkan physical device"
        );

        Ok(Arc::new(Self {
            entry,
            instance,
            physical_device: picked.physical_device,
            device_name: picked.device_name,
            vendor_id: picked.vendor_id,
            device_id: picked.device_id,
            pipeline_cache_uuid: picked.pipeline_cache_uuid,
            driver_id: picked.driver_id,
            is_nvidia_proprietary: picked.is_nvidia_proprietary,
            pipeline_creation_cache_control: picked.pipeline_creation_cache_control,
            subgroup_size: picked.subgroup_size,
            timestamp_period_ns: picked.timestamp_period_ns,
            debug_utils,
            surface_loader,
            has_wayland,
            has_xcb,
            has_headless,
            has_swapchain_colorspace,
            has_surface_maintenance1,
            debug_messenger,
            recent_debug_messages,
        }))
    }

    pub fn flush_debug_messages(&self) {
        let mut guard = self
            .recent_debug_messages
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while let Some(msg) = guard.pop_front() {
            tracing::warn!(target: "larp_gpu_vk::validation", "{msg}");
        }
    }
}

impl Drop for VkInstance {
    fn drop(&mut self) {
        if let (Some(loader), Some(messenger)) = (&self.debug_utils, self.debug_messenger.take()) {
            unsafe { loader.destroy_debug_utils_messenger(messenger, None) };
        }
        unsafe { self.instance.destroy_instance(None) };
    }
}

struct PickedDevice {
    physical_device: vk::PhysicalDevice,
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    pipeline_cache_uuid: [u8; 16],
    driver_id: vk::DriverId,
    is_nvidia_proprietary: bool,
    pipeline_creation_cache_control: bool,
    subgroup_size: u32,
    timestamp_period_ns: f32,
    score: u32,
}

fn pick_physical_device(instance: &ash::Instance) -> BackendResult<PickedDevice> {
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| vk_err("vkEnumeratePhysicalDevices", e))?;
    if devices.is_empty() {
        return Err(BackendError::Unsupported(
            "no Vulkan physical devices found".into(),
        ));
    }

    let filter = std::env::var("LARP_VK_DEVICE")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    let mut all_candidates = Vec::with_capacity(devices.len());
    let mut filtered_candidates = Vec::new();

    for pdevice in devices {
        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
        unsafe { instance.get_physical_device_properties2(pdevice, &mut props2) };
        let props = props2.properties;

        let driver_id = if props.api_version >= vk::API_VERSION_1_2 {
            let mut drv = vk::PhysicalDeviceDriverProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drv);
            unsafe { instance.get_physical_device_properties2(pdevice, &mut p2) };
            drv.driver_id
        } else {
            vk::DriverId::default()
        };
        let pipeline_creation_cache_control = props.api_version >= vk::API_VERSION_1_3 && {
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f13);
            unsafe { instance.get_physical_device_features2(pdevice, &mut f2) };
            f13.pipeline_creation_cache_control == vk::TRUE
        };

        let device_name = props
            .device_name_as_c_str()
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "unknown".into());
        let name_lower = device_name.to_ascii_lowercase();

        let dev_exts =
            unsafe { instance.enumerate_device_extension_properties(pdevice) }.unwrap_or_default();
        let has_desc_buf = has_ext(&dev_exts, vk::EXT_DESCRIPTOR_BUFFER_NAME);
        let has_gpl = has_ext(&dev_exts, vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME);

        let type_score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 300,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 200,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 150,
            vk::PhysicalDeviceType::CPU => 100,
            _ => 50,
        };
        let mut score = type_score;
        if props.api_version >= vk::API_VERSION_1_3 {
            score += 500;
            if has_desc_buf && has_gpl {
                score += 1000;
            }
        }
        if props.api_version >= vk::make_api_version(0, 1, 4, 0) {
            score += 50;
        }

        let matches_filter = match filter.as_deref() {
            None => false,
            Some("nvidia") => props.vendor_id == 0x10DE || name_lower.contains("nvidia"),
            Some("lavapipe") => {
                props.device_type == vk::PhysicalDeviceType::CPU
                    || name_lower.contains("llvmpipe")
                    || name_lower.contains("lavapipe")
            }
            Some("radv" | "amd") => {
                props.vendor_id == 0x1002
                    || name_lower.contains("amd")
                    || name_lower.contains("radeon")
            }
            Some(substr) => name_lower.contains(substr),
        };

        let candidate = PickedDevice {
            physical_device: pdevice,
            device_name,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            pipeline_cache_uuid: props.pipeline_cache_uuid,
            driver_id,
            is_nvidia_proprietary: driver_id == vk::DriverId::NVIDIA_PROPRIETARY,
            pipeline_creation_cache_control,
            subgroup_size: subgroup_props.subgroup_size.max(1),
            timestamp_period_ns: props.limits.timestamp_period,
            score,
        };

        if matches_filter {
            filtered_candidates.push(candidate);
        } else {
            all_candidates.push(candidate);
        }
    }

    let pool = if !filtered_candidates.is_empty() {
        filtered_candidates
    } else {
        if let Some(ref f) = filter {
            tracing::warn!(filter = %f, "LARP_VK_DEVICE matched no GPU; falling back to default");
        }
        all_candidates
    };

    pool.into_iter()
        .max_by_key(|c| c.score)
        .ok_or_else(|| BackendError::Unsupported("no suitable Vulkan physical device".into()))
}

unsafe extern "system" fn debug_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _message_types: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    p_user_data: *mut c_void,
) -> vk::Bool32 {
    let msg = if p_callback_data.is_null() {
        String::from("<null callback data>")
    } else {
        let data = unsafe { &*p_callback_data };
        if data.p_message.is_null() {
            String::from("<null message>")
        } else {
            unsafe { CStr::from_ptr(data.p_message) }
                .to_string_lossy()
                .into_owned()
        }
    };

    if message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        tracing::error!(target: "larp_gpu_vk::validation", "{msg}");
    } else if message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
        tracing::warn!(target: "larp_gpu_vk::validation", "{msg}");
    } else {
        tracing::debug!(target: "larp_gpu_vk::validation", "{msg}");
    }

    if !p_user_data.is_null()
        && message_severity.intersects(
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
        )
    {
        let queue = unsafe { &*(p_user_data as *const Mutex<VecDeque<String>>) };
        if let Ok(mut guard) = queue.lock() {
            if guard.len() >= MAX_RECENT_DEBUG_MESSAGES {
                guard.pop_front();
            }
            guard.push_back(msg);
        }
    }

    vk::FALSE
}

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

fn has_ext(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter()
        .any(|e| e.extension_name_as_c_str().ok() == Some(name))
}

fn has_layer(layers: &[vk::LayerProperties], name: &CStr) -> bool {
    layers
        .iter()
        .any(|l| l.layer_name_as_c_str().ok() == Some(name))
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

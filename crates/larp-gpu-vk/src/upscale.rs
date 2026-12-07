use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use larp_gpu_abi::{
    BackendError, BackendResult, CmdListHandle, FrameGenCaps, FrameGenCreateDesc, FrameGenEvalDesc,
    FrameGenHandle, ImageId, LatencyMarkerKind, SwapchainHandle, UpscalerCaps, UpscalerCreateDesc,
    UpscalerEvalDesc, UpscalerHandle,
};

use super::cmd::CmdManager;
use super::device::VkDevice;
use super::resource::{ResourceStore, dxgi_to_vk_format};
use super::swapchain::SwapchainManager;

const NGX_SUCCESS: u32 = 1;
const NGX_VERSION_API: u32 = 0x15;
const NGX_ENGINE_CUSTOM: i32 = 0;
const NGX_FEATURE_SUPER_SAMPLING: i32 = 1;
const NGX_FEATURE_FRAME_GENERATION: i32 = 11;
const NGX_RESOURCE_VK_TYPE_IMAGEVIEW: u32 = 0;
const DLSS_IS_HDR: i32 = 1 << 0;
const DLSS_MV_LOW_RES: i32 = 1 << 1;
const DLSS_MV_JITTERED: i32 = 1 << 2;
const DLSS_DEPTH_INVERTED: i32 = 1 << 3;
const DLSS_AUTO_EXPOSURE: i32 = 1 << 6;
const PROJECT_ID: &CStr = c"6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10";
const NGX_LIB_PATHS: &[&str] = &[
    "/usr/lib/libnvidia-ngx.so.1",
    "libnvidia-ngx.so.1",
    "libnvidia-ngx.so",
];

fn ngx_succeeded(result: u32) -> bool {
    result & 0xFFF0_0000 != 0xBAD0_0000
}

fn wide_linux(s: &str) -> Vec<u32> {
    s.chars().map(u32::from).chain(Some(0)).collect()
}

type FnNgxRequiredExtensions = unsafe extern "C" fn(
    *mut u32,
    *mut *const *const c_char,
    *mut u32,
    *mut *const *const c_char,
) -> u32;

type FnNgxLogCallback = unsafe extern "C" fn(*const c_char, u32, i32);

#[repr(C)]
struct NgxCommonInfo {
    paths: *const *const u32,
    path_count: u32,
    internal: *mut c_void,
    log: Option<FnNgxLogCallback>,
    log_level: u32,
    other_sinks_off: bool,
}

unsafe impl Send for NgxCommonInfo {}
unsafe impl Sync for NgxCommonInfo {}

#[repr(C)]
struct NgxParams {
    vtable: *const usize,
}

#[repr(C)]
struct NgxImageViewInfoVk {
    image_view: vk::ImageView,
    image: vk::Image,
    subresource_range: vk::ImageSubresourceRange,
    format: vk::Format,
    width: u32,
    height: u32,
}

#[repr(C)]
struct NgxResourceVk {
    image_view_info: NgxImageViewInfoVk,
    res_type: u32,
    read_write: bool,
}

type FnNgxVkInitProjectIdExt = unsafe extern "C" fn(
    *const c_char,
    i32,
    *const c_char,
    *const u32,
    vk::Instance,
    vk::PhysicalDevice,
    vk::Device,
    *const c_void,
    *const c_void,
    u32,
    *const NgxCommonInfo,
) -> u32;

type FnNgxVkInitProjectId = unsafe extern "C" fn(
    *const c_char,
    i32,
    *const c_char,
    *const u32,
    vk::Instance,
    vk::PhysicalDevice,
    vk::Device,
    u32,
    *const NgxCommonInfo,
) -> u32;

type FnNgxVkShutdown1 = unsafe extern "C" fn(vk::Device, *mut u32) -> u32;
type FnNgxVkGetParams = unsafe extern "C" fn(*mut *mut NgxParams) -> u32;
type FnNgxVkDestroyParams = unsafe extern "C" fn(*mut NgxParams) -> u32;
type FnNgxVkCreateFeature =
    unsafe extern "C" fn(vk::CommandBuffer, i32, *mut NgxParams, *mut *mut c_void) -> u32;
type FnNgxVkEvaluateFeature =
    unsafe extern "C" fn(vk::CommandBuffer, *const c_void, *const NgxParams, *const c_void) -> u32;
type FnNgxVkReleaseFeature = unsafe extern "C" fn(*mut c_void) -> u32;

type FnSetLatencySleepModeNV = unsafe extern "system" fn(
    vk::Device,
    vk::SwapchainKHR,
    *const vk::LatencySleepModeInfoNV<'_>,
) -> vk::Result;

type FnLatencySleepNV = unsafe extern "system" fn(
    vk::Device,
    vk::SwapchainKHR,
    *const vk::LatencySleepInfoNV<'_>,
) -> vk::Result;

type FnSetLatencyMarkerNV =
    unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, *const vk::SetLatencyMarkerInfoNV<'_>);

#[derive(Clone, Copy)]
struct ParamLayout {
    set_u32: usize,
    set_i32: usize,
    set_f32: usize,
    set_ptr: usize,
    get_u32: usize,
    get_i32: usize,
    get_f32: usize,
    get_ptr: usize,
    name: &'static str,
}

const PARAM_LAYOUTS: [ParamLayout; 3] = [
    ParamLayout {
        set_u32: 3,
        set_i32: 4,
        set_f32: 1,
        set_ptr: 7,
        get_u32: 11,
        get_i32: 12,
        get_f32: 9,
        get_ptr: 15,
        name: "itanium declared with d3d slots",
    },
    ParamLayout {
        set_u32: 3,
        set_i32: 4,
        set_f32: 1,
        set_ptr: 5,
        get_u32: 9,
        get_i32: 10,
        get_f32: 7,
        get_ptr: 11,
        name: "itanium declared without d3d slots",
    },
    ParamLayout {
        set_u32: 4,
        set_i32: 3,
        set_f32: 6,
        set_ptr: 0,
        get_u32: 12,
        get_i32: 11,
        get_f32: 14,
        get_ptr: 8,
        name: "reverse overload order",
    },
];

#[derive(Clone, Copy)]
struct ParamMap {
    params: *mut NgxParams,
    layout: ParamLayout,
}

impl ParamMap {
    fn slot(&self, index: usize) -> usize {
        unsafe { (*self.params).vtable.add(index).read() }
    }

    fn set_u32(&self, name: &CStr, value: u32) {
        let f: unsafe extern "C" fn(*mut NgxParams, *const c_char, u32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_u32)) };
        unsafe { f(self.params, name.as_ptr(), value) };
    }

    fn set_i32(&self, name: &CStr, value: i32) {
        let f: unsafe extern "C" fn(*mut NgxParams, *const c_char, i32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_i32)) };
        unsafe { f(self.params, name.as_ptr(), value) };
    }

    fn set_f32(&self, name: &CStr, value: f32) {
        let f: unsafe extern "C" fn(*mut NgxParams, *const c_char, f32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_f32)) };
        unsafe { f(self.params, name.as_ptr(), value) };
    }

    fn set_ptr(&self, name: &CStr, value: *const c_void) {
        let f: unsafe extern "C" fn(*mut NgxParams, *const c_char, *const c_void) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_ptr)) };
        unsafe { f(self.params, name.as_ptr(), value) };
    }

    fn get_u32(&self, name: &CStr) -> Option<u32> {
        let mut out = 0u32;
        let f: unsafe extern "C" fn(*const NgxParams, *const c_char, *mut u32) -> u32 =
            unsafe { std::mem::transmute(self.slot(self.layout.get_u32)) };
        let res = unsafe { f(self.params, name.as_ptr(), &mut out) };
        ngx_succeeded(res).then_some(out)
    }

    fn get_i32(&self, name: &CStr) -> Option<i32> {
        let mut out = 0i32;
        let f: unsafe extern "C" fn(*const NgxParams, *const c_char, *mut i32) -> u32 =
            unsafe { std::mem::transmute(self.slot(self.layout.get_i32)) };
        let res = unsafe { f(self.params, name.as_ptr(), &mut out) };
        ngx_succeeded(res).then_some(out)
    }

    fn get_f32(&self, name: &CStr) -> Option<f32> {
        let mut out = 0f32;
        let f: unsafe extern "C" fn(*const NgxParams, *const c_char, *mut f32) -> u32 =
            unsafe { std::mem::transmute(self.slot(self.layout.get_f32)) };
        let res = unsafe { f(self.params, name.as_ptr(), &mut out) };
        ngx_succeeded(res).then_some(out)
    }

    fn get_ptr(&self, name: &CStr) -> Option<*mut c_void> {
        let mut out: *mut c_void = std::ptr::null_mut();
        let f: unsafe extern "C" fn(*const NgxParams, *const c_char, *mut *mut c_void) -> u32 =
            unsafe { std::mem::transmute(self.slot(self.layout.get_ptr)) };
        let res = unsafe { f(self.params, name.as_ptr(), &mut out) };
        ngx_succeeded(res).then_some(out)
    }
}

unsafe extern "C" fn ngx_log_callback(message: *const c_char, _level: u32, _feature: i32) {
    if message.is_null() {
        return;
    }
    let text = unsafe { CStr::from_ptr(message) };
    tracing::debug!("NGX: {}", text.to_string_lossy().trim_end());
}

fn probe_param_layout(
    allocate: FnNgxVkGetParams,
    destroy: FnNgxVkDestroyParams,
) -> Option<ParamLayout> {
    let sentinel = 0x1234_5678usize as *const c_void;
    for layout in PARAM_LAYOUTS {
        let mut params = std::ptr::null_mut();
        if !ngx_succeeded(unsafe { allocate(&mut params) }) || params.is_null() {
            return None;
        }
        let map = ParamMap { params, layout };
        map.set_u32(c"larp.probe.u32", 0x1234_5678);
        map.set_f32(c"larp.probe.f32", 2.5);
        map.set_ptr(c"larp.probe.ptr", sentinel);
        let ok = map.get_u32(c"larp.probe.u32") == Some(0x1234_5678)
            && map.get_f32(c"larp.probe.f32").map(f32::to_bits) == Some(2.5f32.to_bits())
            && map.get_ptr(c"larp.probe.ptr") == Some(sentinel as *mut c_void);
        unsafe { destroy(params) };
        if ok {
            return Some(layout);
        }
    }
    None
}

fn perf_quality(ratio: f32) -> i32 {
    match ratio {
        r if r >= 0.98 => 5,
        r if r >= 0.65 => 2,
        r if r >= 0.57 => 1,
        r if r >= 0.49 => 0,
        _ => 3,
    }
}

pub fn query_ngx_required_extensions() -> (Vec<CString>, Vec<CString>) {
    if std::env::var("LARP_UPSCALER").ok().as_deref() == Some("off") {
        return (Vec::new(), Vec::new());
    }
    let Some(lib) = load_ngx_library() else {
        return (Vec::new(), Vec::new());
    };
    let func: libloading::Symbol<'_, FnNgxRequiredExtensions> =
        match unsafe { lib.get(b"NVSDK_NGX_VULKAN_RequiredExtensions\0") } {
            Ok(sym) => sym,
            Err(_) => return (Vec::new(), Vec::new()),
        };
    let mut inst_count = 0u32;
    let mut inst_ptrs: *const *const c_char = std::ptr::null();
    let mut dev_count = 0u32;
    let mut dev_ptrs: *const *const c_char = std::ptr::null();
    let status = unsafe {
        func(
            &mut inst_count,
            &mut inst_ptrs,
            &mut dev_count,
            &mut dev_ptrs,
        )
    };
    if status != NGX_SUCCESS {
        return (Vec::new(), Vec::new());
    }
    let inst_exts = unsafe { read_cstr_array(inst_ptrs, inst_count) };
    let dev_exts = unsafe { read_cstr_array(dev_ptrs, dev_count) };
    (inst_exts, dev_exts)
}

fn load_ngx_library() -> Option<libloading::Library> {
    for path in NGX_LIB_PATHS {
        if let Ok(lib) = unsafe { libloading::Library::new(path) } {
            return Some(lib);
        }
    }
    None
}

unsafe fn read_cstr_array(ptrs: *const *const c_char, count: u32) -> Vec<CString> {
    if ptrs.is_null() || count == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count as usize);
    for i in 0..count as usize {
        let p = unsafe { *ptrs.add(i) };
        if !p.is_null() {
            let cs = unsafe { CStr::from_ptr(p) };
            out.push(cs.to_owned());
        }
    }
    out
}

struct LowLatency2 {
    set_sleep_mode: FnSetLatencySleepModeNV,
    sleep: FnLatencySleepNV,
    set_marker: FnSetLatencyMarkerNV,
    sleep_sem: vk::Semaphore,
    sleep_counter: AtomicU64,
}

impl LowLatency2 {
    fn load(device: &VkDevice) -> Option<Self> {
        if !device.has_low_latency2 {
            return None;
        }
        let get_fn = |name: &CStr| -> Option<*const c_void> {
            unsafe {
                device
                    .instance
                    .instance
                    .get_device_proc_addr(device.raw.handle(), name.as_ptr())
                    .map(|p| p as *const c_void)
            }
        };
        let p_mode = get_fn(c"vkSetLatencySleepModeNV")?;
        let p_sleep = get_fn(c"vkLatencySleepNV")?;
        let p_marker = get_fn(c"vkSetLatencyMarkerNV")?;
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        let sleep_sem = unsafe { device.raw.create_semaphore(&sem_info, None) }.ok()?;
        Some(Self {
            set_sleep_mode: unsafe {
                std::mem::transmute::<*const c_void, FnSetLatencySleepModeNV>(p_mode)
            },
            sleep: unsafe { std::mem::transmute::<*const c_void, FnLatencySleepNV>(p_sleep) },
            set_marker: unsafe {
                std::mem::transmute::<*const c_void, FnSetLatencyMarkerNV>(p_marker)
            },
            sleep_sem,
            sleep_counter: AtomicU64::new(0),
        })
    }
}

struct NgxRuntime {
    _lib: libloading::Library,
    _search_paths: Vec<Box<[u32]>>,
    _search_path_ptrs: Box<[*const u32]>,
    _common_info: Box<NgxCommonInfo>,
    lock: Mutex<()>,
    shutdown1: FnNgxVkShutdown1,
    allocate: FnNgxVkGetParams,
    destroy: FnNgxVkDestroyParams,
    create: FnNgxVkCreateFeature,
    evaluate: FnNgxVkEvaluateFeature,
    release: FnNgxVkReleaseFeature,
    layout: ParamLayout,
    initialized: bool,
    dlss_available: bool,
    dlss_reason: Option<String>,
    dlss_fg_available: bool,
    dlss_fg_max_generated: u32,
    dlss_fg_reason: Option<String>,
}

unsafe impl Send for NgxRuntime {}
unsafe impl Sync for NgxRuntime {}

impl NgxRuntime {
    fn init(lib: libloading::Library, device: &VkDevice) -> Result<Self, String> {
        let load_sym = |name: &[u8]| -> Result<*const c_void, String> {
            unsafe { lib.get::<*const c_void>(name) }
                .map(|s| *s)
                .map_err(|_| {
                    let s = String::from_utf8_lossy(name);
                    format!("libnvidia-ngx.so.1 missing {}", s.trim_end_matches('\0'))
                })
        };

        let init_ext: Option<FnNgxVkInitProjectIdExt> = unsafe {
            lib.get::<FnNgxVkInitProjectIdExt>(b"NVSDK_NGX_VULKAN_Init_ProjectID_Ext\0")
                .ok()
                .map(|s| *s)
        };
        let init_basic: Option<FnNgxVkInitProjectId> = unsafe {
            lib.get::<FnNgxVkInitProjectId>(b"NVSDK_NGX_VULKAN_Init_ProjectID\0")
                .ok()
                .map(|s| *s)
        };
        if init_ext.is_none() && init_basic.is_none() {
            return Err("libnvidia-ngx.so.1 missing NVSDK_NGX_VULKAN_Init_ProjectID".into());
        }

        let shutdown1: FnNgxVkShutdown1 =
            unsafe { std::mem::transmute(load_sym(b"NVSDK_NGX_VULKAN_Shutdown1\0")?) };
        let get_caps: FnNgxVkGetParams =
            unsafe { std::mem::transmute(load_sym(b"NVSDK_NGX_VULKAN_GetCapabilityParameters\0")?) };
        let allocate: FnNgxVkGetParams =
            unsafe { std::mem::transmute(load_sym(b"NVSDK_NGX_VULKAN_AllocateParameters\0")?) };
        let destroy: FnNgxVkDestroyParams =
            unsafe { std::mem::transmute(load_sym(b"NVSDK_NGX_VULKAN_DestroyParameters\0")?) };
        let create: FnNgxVkCreateFeature =
            unsafe { std::mem::transmute(load_sym(b"NVSDK_NGX_VULKAN_CreateFeature\0")?) };
        let evaluate: FnNgxVkEvaluateFeature =
            unsafe { std::mem::transmute(load_sym(b"NVSDK_NGX_VULKAN_EvaluateFeature\0")?) };
        let release: FnNgxVkReleaseFeature =
            unsafe { std::mem::transmute(load_sym(b"NVSDK_NGX_VULKAN_ReleaseFeature\0")?) };

        let mut search_paths: Vec<Box<[u32]>> = Vec::new();
        let dlss_path_env = std::env::var("LARP_DLSS_PATH")
            .ok()
            .map(|p| p.trim().to_owned())
            .filter(|p| !p.is_empty());
        if let Some(ref p) = dlss_path_env {
            search_paths.push(wide_linux(p).into_boxed_slice());
        }
        let search_path_ptrs: Box<[*const u32]> = search_paths
            .iter()
            .map(|v| v.as_ptr())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let log_on = std::env::var_os("LARP_DLSS_LOG").is_some_and(|v| v == "1");
        let common_info = Box::new(NgxCommonInfo {
            paths: if search_path_ptrs.is_empty() {
                std::ptr::null()
            } else {
                search_path_ptrs.as_ptr()
            },
            path_count: search_path_ptrs.len() as u32,
            internal: std::ptr::null_mut(),
            log: log_on.then_some(ngx_log_callback as FnNgxLogCallback),
            log_level: u32::from(log_on),
            other_sinks_off: false,
        });

        let data_dir = std::env::temp_dir();
        let data_wide = wide_linux(&data_dir.to_string_lossy());
        let vk_inst = device.instance.instance.handle();
        let vk_pd = device.instance.physical_device;
        let vk_dev = device.raw.handle();
        let gipa = device.instance.entry.static_fn().get_instance_proc_addr as *const c_void;
        let gdpa = device.instance.instance.fp_v1_0().get_device_proc_addr as *const c_void;

        let init_res = if let Some(f) = init_ext {
            unsafe {
                f(
                    PROJECT_ID.as_ptr(),
                    NGX_ENGINE_CUSTOM,
                    c"1.0".as_ptr(),
                    data_wide.as_ptr(),
                    vk_inst,
                    vk_pd,
                    vk_dev,
                    gipa,
                    gdpa,
                    NGX_VERSION_API,
                    &*common_info,
                )
            }
        } else if let Some(f) = init_basic {
            unsafe {
                f(
                    PROJECT_ID.as_ptr(),
                    NGX_ENGINE_CUSTOM,
                    c"1.0".as_ptr(),
                    data_wide.as_ptr(),
                    vk_inst,
                    vk_pd,
                    vk_dev,
                    NGX_VERSION_API,
                    &*common_info,
                )
            }
        } else {
            return Err("no NGX init entrypoint".into());
        };

        if !ngx_succeeded(init_res) {
            return Err(format!("NGX Vulkan init failed ({init_res:#x})"));
        }

        let Some(layout) = probe_param_layout(allocate, destroy) else {
            let mut rem = 0u32;
            let _ = unsafe { shutdown1(vk_dev, &mut rem) };
            return Err("NGX parameter vtable layout unrecognized".into());
        };

        let mut caps_ptr = std::ptr::null_mut();
        let caps_res = unsafe { get_caps(&mut caps_ptr) };
        if !ngx_succeeded(caps_res) || caps_ptr.is_null() {
            let mut rem = 0u32;
            let _ = unsafe { shutdown1(vk_dev, &mut rem) };
            return Err(format!("NGX GetCapabilityParameters failed ({caps_res:#x})"));
        }

        let caps_map = ParamMap {
            params: caps_ptr,
            layout,
        };
        let ss_avail = caps_map.get_i32(c"SuperSampling.Available");
        let ss_old_driver = caps_map.get_i32(c"SuperSampling.NeedsUpdatedDriver");
        let ss_init_res = caps_map.get_i32(c"SuperSampling.FeatureInitResult");
        let fg_avail = caps_map.get_i32(c"FrameGeneration.Available");
        let fg_old_driver = caps_map.get_i32(c"FrameGeneration.NeedsUpdatedDriver");
        let fg_init_res = caps_map.get_i32(c"FrameGeneration.FeatureInitResult");
        let fg_max = caps_map.get_u32(c"DLSSG.MultiFrameCountMax").unwrap_or(1);
        unsafe { destroy(caps_ptr) };

        let path_note = dlss_path_env
            .as_deref()
            .unwrap_or("unset (LARP_DLSS_PATH)");
        let (dlss_available, dlss_reason) = if ss_old_driver.is_some_and(|v| v != 0) {
            (false, Some("DLSS requires a newer NVIDIA driver".into()))
        } else if ss_avail == Some(1) {
            (true, None)
        } else {
            let init_hex = ss_init_res.map(|v| format!("{:#x}", v as u32));
            (
                false,
                Some(format!(
                    "DLSS unavailable (SuperSampling.Available={ss_avail:?}, FeatureInitResult={init_hex:?}, search_path={path_note})"
                )),
            )
        };

        let (dlss_fg_available, dlss_fg_max_generated, dlss_fg_reason) = if !device.has_optical_flow
        {
            (false, 0, Some("VK_NV_optical_flow unavailable".into()))
        } else if fg_old_driver.is_some_and(|v| v != 0) {
            (
                false,
                0,
                Some("DLSS Frame Generation requires a newer NVIDIA driver".into()),
            )
        } else if fg_avail == Some(1) {
            (true, fg_max.clamp(1, 3), None)
        } else {
            let init_hex = fg_init_res.map(|v| format!("{:#x}", v as u32));
            (
                false,
                0,
                Some(format!(
                    "DLSS Frame Generation unavailable (FrameGeneration.Available={fg_avail:?}, FeatureInitResult={init_hex:?}, search_path={path_note})"
                )),
            )
        };

        tracing::info!(
            dlss_available,
            dlss_fg_available,
            dlss_fg_max_generated,
            layout = layout.name,
            "NGX Vulkan runtime initialized"
        );

        Ok(Self {
            _lib: lib,
            _search_paths: search_paths,
            _search_path_ptrs: search_path_ptrs,
            _common_info: common_info,
            lock: Mutex::new(()),
            shutdown1,
            allocate,
            destroy,
            create,
            evaluate,
            release,
            layout,
            initialized: true,
            dlss_available,
            dlss_reason,
            dlss_fg_available,
            dlss_fg_max_generated,
            dlss_fg_reason,
        })
    }
}

struct UpscalerState {
    handle: *mut c_void,
    params: *mut NgxParams,
}

unsafe impl Send for UpscalerState {}

struct FrameGenState {
    handle: *mut c_void,
    params: *mut NgxParams,
    desc: FrameGenCreateDesc,
}

unsafe impl Send for FrameGenState {}

struct SlotTable<T> {
    slots: Vec<(u32, Option<T>)>,
    free: Vec<u32>,
}

impl<T> SlotTable<T> {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
        }
    }

    fn insert(&mut self, value: T) -> (u32, u32) {
        if let Some(index) = self.free.pop() {
            let slot = &mut self.slots[index as usize];
            slot.0 = slot.0.wrapping_add(1).max(1);
            slot.1 = Some(value);
            (index, slot.0)
        } else {
            let index = self.slots.len() as u32;
            self.slots.push((1, Some(value)));
            (index, 1)
        }
    }

    fn remove(&mut self, index: u32, generation: u32) -> Option<T> {
        let slot = self.slots.get_mut(index as usize)?;
        if slot.0 != generation {
            return None;
        }
        let value = slot.1.take()?;
        self.free.push(index);
        Some(value)
    }

    fn get(&self, index: u32, generation: u32) -> Option<&T> {
        let (slot_gen, entry) = self.slots.get(index as usize)?;
        if *slot_gen == generation {
            entry.as_ref()
        } else {
            None
        }
    }

    fn drain_all(&mut self) -> Vec<T> {
        self.free.clear();
        self.slots
            .iter_mut()
            .filter_map(|(_, entry)| entry.take())
            .collect()
    }
}

pub struct UpscaleManager {
    device: Arc<VkDevice>,
    resources: Arc<ResourceStore>,
    swapchain: Arc<SwapchainManager>,
    cmd: Arc<CmdManager>,
    ngx: Option<NgxRuntime>,
    ngx_reason: Option<String>,
    low_latency: Option<LowLatency2>,
    upscalers: Mutex<SlotTable<UpscalerState>>,
    framegens: Mutex<SlotTable<FrameGenState>>,
}

impl UpscaleManager {
    pub fn new(
        device: Arc<VkDevice>,
        resources: Arc<ResourceStore>,
        swapchain: Arc<SwapchainManager>,
        cmd: Arc<CmdManager>,
    ) -> Self {
        let low_latency = LowLatency2::load(&device);
        let (ngx, ngx_reason) = probe_ngx(&device);
        Self {
            device,
            resources,
            swapchain,
            cmd,
            ngx,
            ngx_reason,
            low_latency,
            upscalers: Mutex::new(SlotTable::new()),
            framegens: Mutex::new(SlotTable::new()),
        }
    }

    fn build_ngx_image_resource(
        &self,
        id: ImageId,
        read_write: bool,
    ) -> BackendResult<NgxResourceVk> {
        let entry = self
            .resources
            .get_image(id)
            .ok_or(BackendError::InvalidHandle("image"))?;
        let aspect = if entry.aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let image_view = self.resources.get_or_create_image_view(
            id,
            vk::ImageViewType::TYPE_2D,
            entry.vk_format,
            aspect,
            0,
            1,
            0,
            1,
            vk::ComponentMapping::default(),
        )?;
        Ok(NgxResourceVk {
            image_view_info: NgxImageViewInfoVk {
                image_view,
                image: entry.image,
                subresource_range: vk::ImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                format: entry.vk_format,
                width: entry.desc.width as u32,
                height: entry.desc.height,
            },
            res_type: NGX_RESOURCE_VK_TYPE_IMAGEVIEW,
            read_write,
        })
    }

    pub fn upscaler_prepare(&self) -> UpscalerCaps {
        if let Some(ngx) = self.ngx.as_ref() {
            UpscalerCaps {
                dlss: ngx.dlss_available,
                fsr: false,
                reason: if ngx.dlss_available {
                    None
                } else {
                    ngx.dlss_reason.clone()
                },
            }
        } else {
            UpscalerCaps {
                dlss: false,
                fsr: false,
                reason: self.ngx_reason.clone(),
            }
        }
    }

    pub fn upscaler_create(
        &self,
        cmd: CmdListHandle,
        desc: &UpscalerCreateDesc,
    ) -> BackendResult<UpscalerHandle> {
        self.cmd.end_rendering_and_invalidate(cmd);
        let Some(ngx) = self.ngx.as_ref().filter(|n| n.dlss_available) else {
            let reason = self
                .ngx
                .as_ref()
                .and_then(|n| n.dlss_reason.clone())
                .or_else(|| self.ngx_reason.clone())
                .unwrap_or_else(|| "NVIDIA Vulkan NGX DLSS unavailable".into());
            return Err(BackendError::Unsupported(reason));
        };
        let vk_cmd = self
            .cmd
            .raw_cmd_buf(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;

        let _guard = ngx.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut params = std::ptr::null_mut();
        let alloc_res = unsafe { (ngx.allocate)(&mut params) };
        if !ngx_succeeded(alloc_res) || params.is_null() {
            return Err(BackendError::Driver {
                code: i64::from(alloc_res),
                message: format!("NGX AllocateParameters failed ({alloc_res:#x})"),
            });
        }

        let map = ParamMap {
            params,
            layout: ngx.layout,
        };
        let quality = perf_quality(desc.render_width as f32 / desc.output_width.max(1) as f32);
        let mut flags = DLSS_MV_LOW_RES;
        if desc.hdr {
            flags |= DLSS_IS_HDR;
        }
        if desc.mv_jittered {
            flags |= DLSS_MV_JITTERED;
        }
        if desc.depth_inverted {
            flags |= DLSS_DEPTH_INVERTED;
        }
        if desc.auto_exposure {
            flags |= DLSS_AUTO_EXPOSURE;
        }

        map.set_u32(c"CreationNodeMask", 1);
        map.set_u32(c"VisibilityNodeMask", 1);
        map.set_u32(c"Width", desc.render_width);
        map.set_u32(c"Height", desc.render_height);
        map.set_u32(c"OutWidth", desc.output_width);
        map.set_u32(c"OutHeight", desc.output_height);
        map.set_i32(c"PerfQualityValue", quality);
        map.set_i32(c"DLSS.Feature.Create.Flags", flags);
        map.set_i32(c"DLSS.Enable.Output.Subrects", 0);
        map.set_i32(c"FreeMemOnReleaseFeature", 1);
        for hint in [
            c"DLSS.Hint.Render.Preset.DLAA",
            c"DLSS.Hint.Render.Preset.Quality",
            c"DLSS.Hint.Render.Preset.Balanced",
            c"DLSS.Hint.Render.Preset.Performance",
            c"DLSS.Hint.Render.Preset.UltraPerformance",
            c"DLSS.Hint.Render.Preset.UltraQuality",
        ] {
            map.set_u32(hint, desc.preset);
        }

        let mut handle = std::ptr::null_mut();
        let create_res =
            unsafe { (ngx.create)(vk_cmd, NGX_FEATURE_SUPER_SAMPLING, params, &mut handle) };
        if !ngx_succeeded(create_res) || handle.is_null() {
            unsafe { (ngx.destroy)(params) };
            return Err(BackendError::Driver {
                code: i64::from(create_res),
                message: format!("NGX CreateFeature(SuperSampling) failed ({create_res:#x})"),
            });
        }

        let mut table = self.upscalers.lock().unwrap_or_else(|e| e.into_inner());
        let (index, generation) = table.insert(UpscalerState { handle, params });
        Ok(UpscalerHandle::from_parts(index, generation))
    }

    pub fn upscaler_evaluate(
        &self,
        cmd: CmdListHandle,
        handle: UpscalerHandle,
        eval: &UpscalerEvalDesc,
    ) -> BackendResult<()> {
        self.cmd.end_rendering_and_invalidate(cmd);
        let Some(ngx) = self.ngx.as_ref().filter(|n| n.dlss_available) else {
            return Err(BackendError::Unsupported(
                "NVIDIA Vulkan NGX DLSS unavailable".into(),
            ));
        };
        let vk_cmd = self
            .cmd
            .raw_cmd_buf(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;

        let color_res = self.build_ngx_image_resource(eval.color, false)?;
        let output_res = self.build_ngx_image_resource(eval.output, true)?;
        let depth_res = self.build_ngx_image_resource(eval.depth, false)?;
        let mv_res = self.build_ngx_image_resource(eval.motion_vectors, false)?;
        let exposure_res = match eval.exposure {
            Some(img) => Some(self.build_ngx_image_resource(img, false)?),
            None => None,
        };

        let table = self.upscalers.lock().unwrap_or_else(|e| e.into_inner());
        let state = table
            .get(handle.index(), handle.generation())
            .ok_or(BackendError::InvalidHandle("upscaler"))?;
        let feat_handle = state.handle;
        let feat_params = state.params;
        drop(table);

        let _guard = ngx.lock.lock().unwrap_or_else(|e| e.into_inner());
        let map = ParamMap {
            params: feat_params,
            layout: ngx.layout,
        };
        map.set_ptr(c"Color", (&raw const color_res).cast());
        map.set_ptr(c"Output", (&raw const output_res).cast());
        map.set_ptr(c"Depth", (&raw const depth_res).cast());
        map.set_ptr(c"MotionVectors", (&raw const mv_res).cast());
        map.set_ptr(
            c"ExposureTexture",
            exposure_res
                .as_ref()
                .map_or(std::ptr::null(), |r| (r as *const NgxResourceVk).cast()),
        );
        map.set_f32(c"Jitter.Offset.X", eval.jitter[0]);
        map.set_f32(c"Jitter.Offset.Y", eval.jitter[1]);
        map.set_f32(
            c"MV.Scale.X",
            if eval.mv_scale[0] == 0.0 {
                1.0
            } else {
                eval.mv_scale[0]
            },
        );
        map.set_f32(
            c"MV.Scale.Y",
            if eval.mv_scale[1] == 0.0 {
                1.0
            } else {
                eval.mv_scale[1]
            },
        );
        map.set_i32(c"Reset", i32::from(eval.reset));
        map.set_f32(c"Sharpness", eval.sharpness);
        map.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", eval.render_size[0]);
        map.set_u32(
            c"DLSS.Render.Subrect.Dimensions.Height",
            eval.render_size[1],
        );
        map.set_f32(
            c"DLSS.Pre.Exposure",
            if eval.pre_exposure == 0.0 {
                1.0
            } else {
                eval.pre_exposure
            },
        );
        map.set_f32(c"DLSS.Exposure.Scale", 1.0);

        let eval_res =
            unsafe { (ngx.evaluate)(vk_cmd, feat_handle, feat_params, std::ptr::null()) };
        if !ngx_succeeded(eval_res) {
            return Err(BackendError::Driver {
                code: i64::from(eval_res),
                message: format!("NGX EvaluateFeature(SuperSampling) failed ({eval_res:#x})"),
            });
        }
        Ok(())
    }

    pub fn upscaler_destroy(&self, handle: UpscalerHandle) {
        let removed = {
            let mut table = self.upscalers.lock().unwrap_or_else(|e| e.into_inner());
            table.remove(handle.index(), handle.generation())
        };
        if let (Some(state), Some(ngx)) = (removed, self.ngx.as_ref()) {
            let _guard = ngx.lock.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                let _ = (ngx.release)(state.handle);
                let _ = (ngx.destroy)(state.params);
            }
        }
    }

    pub fn framegen_caps(&self) -> FrameGenCaps {
        if let Some(ngx) = self.ngx.as_ref() {
            if ngx.dlss_fg_available && self.device.has_optical_flow {
                return FrameGenCaps {
                    dlss_max_generated: ngx.dlss_fg_max_generated,
                    fsr_supported: false,
                    reason: None,
                };
            }
            return FrameGenCaps {
                dlss_max_generated: 0,
                fsr_supported: false,
                reason: ngx
                    .dlss_fg_reason
                    .clone()
                    .or_else(|| Some("DLSS Frame Generation unavailable".into())),
            };
        }
        FrameGenCaps {
            dlss_max_generated: 0,
            fsr_supported: false,
            reason: Some(
                self.ngx_reason
                    .clone()
                    .unwrap_or_else(|| "no NVIDIA Vulkan NGX / VK_NV_optical_flow".into()),
            ),
        }
    }

    pub fn framegen_create(
        &self,
        cmd: CmdListHandle,
        desc: &FrameGenCreateDesc,
    ) -> BackendResult<FrameGenHandle> {
        self.cmd.end_rendering_and_invalidate(cmd);
        let Some(ngx) = self
            .ngx
            .as_ref()
            .filter(|n| n.dlss_fg_available && self.device.has_optical_flow)
        else {
            let reason = self
                .ngx
                .as_ref()
                .and_then(|n| n.dlss_fg_reason.clone())
                .or_else(|| self.ngx_reason.clone())
                .unwrap_or_else(|| "no NVIDIA Vulkan NGX / VK_NV_optical_flow".into());
            return Err(BackendError::Unsupported(reason));
        };
        let vk_cmd = self
            .cmd
            .raw_cmd_buf(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;

        let _guard = ngx.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut params = std::ptr::null_mut();
        let alloc_res = unsafe { (ngx.allocate)(&mut params) };
        if !ngx_succeeded(alloc_res) || params.is_null() {
            return Err(BackendError::Driver {
                code: i64::from(alloc_res),
                message: format!("NGX AllocateParameters(FG) failed ({alloc_res:#x})"),
            });
        }

        let map = ParamMap {
            params,
            layout: ngx.layout,
        };
        let vk_fmt = dxgi_to_vk_format(desc.color_format, false);
        map.set_u32(c"CreationNodeMask", 1);
        map.set_u32(c"VisibilityNodeMask", 1);
        map.set_u32(c"DLSSG.BackbufferFormat", vk_fmt.as_raw() as u32);
        map.set_u32(c"DLSSG.InternalWidth", desc.width);
        map.set_u32(c"DLSSG.InternalHeight", desc.height);
        map.set_u32(c"DLSSG.DynamicResolution", 0);
        map.set_i32(c"FreeMemOnReleaseFeature", 1);

        let mut handle = std::ptr::null_mut();
        let create_res =
            unsafe { (ngx.create)(vk_cmd, NGX_FEATURE_FRAME_GENERATION, params, &mut handle) };
        if !ngx_succeeded(create_res) || handle.is_null() {
            unsafe { (ngx.destroy)(params) };
            return Err(BackendError::Driver {
                code: i64::from(create_res),
                message: format!("NGX CreateFeature(FrameGeneration) failed ({create_res:#x})"),
            });
        }

        let mut table = self.framegens.lock().unwrap_or_else(|e| e.into_inner());
        let (index, generation) = table.insert(FrameGenState {
            handle,
            params,
            desc: *desc,
        });
        Ok(FrameGenHandle::from_parts(index, generation))
    }

    pub fn framegen_evaluate(
        &self,
        cmd: CmdListHandle,
        handle: FrameGenHandle,
        eval: &FrameGenEvalDesc,
    ) -> BackendResult<()> {
        self.cmd.end_rendering_and_invalidate(cmd);
        let Some(ngx) = self
            .ngx
            .as_ref()
            .filter(|n| n.dlss_fg_available && self.device.has_optical_flow)
        else {
            return Err(BackendError::Unsupported(
                "no NVIDIA Vulkan NGX / VK_NV_optical_flow".into(),
            ));
        };
        let vk_cmd = self
            .cmd
            .raw_cmd_buf(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;

        let back_res = self.build_ngx_image_resource(eval.backbuffer, false)?;
        let depth_res = self.build_ngx_image_resource(eval.depth, false)?;
        let mv_res = self.build_ngx_image_resource(eval.motion_vectors, false)?;
        let out_res = self.build_ngx_image_resource(eval.output, true)?;

        let table = self.framegens.lock().unwrap_or_else(|e| e.into_inner());
        let state = table
            .get(handle.index(), handle.generation())
            .ok_or(BackendError::InvalidHandle("framegen"))?;
        let feat_handle = state.handle;
        let feat_params = state.params;
        let desc = state.desc;
        drop(table);

        let _guard = ngx.lock.lock().unwrap_or_else(|e| e.into_inner());
        let map = ParamMap {
            params: feat_params,
            layout: ngx.layout,
        };
        let w = eval.width.max(1) as f32;
        let h = eval.height.max(1) as f32;
        map.set_ptr(c"DLSSG.Backbuffer", (&raw const back_res).cast());
        map.set_ptr(c"DLSSG.MVecs", (&raw const mv_res).cast());
        map.set_ptr(c"DLSSG.Depth", (&raw const depth_res).cast());
        map.set_ptr(c"DLSSG.HUDLess", std::ptr::null());
        map.set_ptr(c"DLSSG.UI", std::ptr::null());
        map.set_ptr(c"DLSSG.UIAlpha", std::ptr::null());
        map.set_ptr(c"DLSSG.BidirectionalDistortionField", std::ptr::null());
        map.set_ptr(c"DLSSG.OutputInterpolated", (&raw const out_res).cast());
        map.set_ptr(c"DLSSG.OutputReal", std::ptr::null());
        map.set_ptr(c"DLSSG.OutputDisableInterpolation", std::ptr::null());
        map.set_u32(c"DLSSG.MultiFrameCount", desc.max_generated.max(1));
        map.set_u32(c"DLSSG.MultiFrameIndex", 1);
        map.set_f32(c"DLSSG.JitterOffsetX", 2.0 * eval.jitter[0] / w);
        map.set_f32(c"DLSSG.JitterOffsetY", -2.0 * eval.jitter[1] / h);
        map.set_f32(c"DLSSG.MvecScaleX", eval.mv_scale[0]);
        map.set_f32(c"DLSSG.MvecScaleY", eval.mv_scale[1]);
        map.set_f32(c"DLSSG.CameraPinholeOffsetX", 0.0);
        map.set_f32(c"DLSSG.CameraPinholeOffsetY", 0.0);
        map.set_f32(c"DLSSG.CameraPosX", eval.camera_pos[0]);
        map.set_f32(c"DLSSG.CameraPosY", eval.camera_pos[1]);
        map.set_f32(c"DLSSG.CameraPosZ", eval.camera_pos[2]);
        map.set_f32(c"DLSSG.CameraUpX", eval.camera_up[0]);
        map.set_f32(c"DLSSG.CameraUpY", eval.camera_up[1]);
        map.set_f32(c"DLSSG.CameraUpZ", eval.camera_up[2]);
        map.set_f32(c"DLSSG.CameraRightX", eval.camera_right[0]);
        map.set_f32(c"DLSSG.CameraRightY", eval.camera_right[1]);
        map.set_f32(c"DLSSG.CameraRightZ", eval.camera_right[2]);
        map.set_f32(c"DLSSG.CameraFwdX", eval.camera_fwd[0]);
        map.set_f32(c"DLSSG.CameraFwdY", eval.camera_fwd[1]);
        map.set_f32(c"DLSSG.CameraFwdZ", eval.camera_fwd[2]);
        map.set_f32(c"DLSSG.CameraNear", eval.camera_near);
        map.set_f32(c"DLSSG.CameraFar", eval.camera_far);
        map.set_f32(c"DLSSG.CameraFOV", eval.camera_fov);
        map.set_f32(c"DLSSG.CameraAspectRatio", w / h);
        map.set_u32(c"DLSSG.ColorBuffersHDR", u32::from(desc.hdr));
        map.set_u32(c"DLSSG.DepthInverted", u32::from(desc.depth_inverted));
        map.set_u32(c"DLSSG.CameraMotionIncluded", 1);
        map.set_u32(c"DLSSG.Reset", u32::from(eval.reset));
        map.set_u32(c"DLSSG.NotRenderingGameFrames", 0);
        map.set_u32(c"DLSSG.OrthoProjection", 0);
        map.set_u32(c"DLSSG.MvecDilated", 0);
        map.set_u32(c"DLSSG.MvecJittered", 0);
        map.set_u32(c"DLSSG.MenuDetectionEnabled", 0);
        map.set_u32(c"DLSSG.MVecsSubrectBaseX", 0);
        map.set_u32(c"DLSSG.MVecsSubrectBaseY", 0);
        map.set_u32(c"DLSSG.MVecsSubrectWidth", eval.width);
        map.set_u32(c"DLSSG.MVecsSubrectHeight", eval.height);
        map.set_u32(c"DLSSG.DepthSubrectBaseX", 0);
        map.set_u32(c"DLSSG.DepthSubrectBaseY", 0);
        map.set_u32(c"DLSSG.DepthSubrectWidth", eval.width);
        map.set_u32(c"DLSSG.DepthSubrectHeight", eval.height);

        let eval_res =
            unsafe { (ngx.evaluate)(vk_cmd, feat_handle, feat_params, std::ptr::null()) };
        if !ngx_succeeded(eval_res) {
            return Err(BackendError::Driver {
                code: i64::from(eval_res),
                message: format!("NGX EvaluateFeature(FrameGeneration) failed ({eval_res:#x})"),
            });
        }
        Ok(())
    }

    pub fn framegen_destroy(&self, handle: FrameGenHandle) {
        let removed = {
            let mut table = self.framegens.lock().unwrap_or_else(|e| e.into_inner());
            table.remove(handle.index(), handle.generation())
        };
        if let (Some(state), Some(ngx)) = (removed, self.ngx.as_ref()) {
            let _guard = ngx.lock.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                let _ = (ngx.release)(state.handle);
                let _ = (ngx.destroy)(state.params);
            }
        }
    }

    pub fn reflex_set_sleep_mode(
        &self,
        swapchain: Option<SwapchainHandle>,
        low_latency: bool,
        boost: bool,
        min_interval_us: u32,
    ) -> bool {
        let Some(ll) = self.low_latency.as_ref() else {
            return false;
        };
        let Some(vk_sc) = swapchain.and_then(|sc| self.swapchain.raw_swapchain(sc)) else {
            return false;
        };
        let info = vk::LatencySleepModeInfoNV::default()
            .low_latency_mode(low_latency)
            .low_latency_boost(boost)
            .minimum_interval_us(min_interval_us);
        let res = unsafe { (ll.set_sleep_mode)(self.device.raw.handle(), vk_sc, &info) };
        res == vk::Result::SUCCESS
    }

    pub fn reflex_sleep(&self, swapchain: Option<SwapchainHandle>, _frame_id: u64) -> bool {
        let Some(ll) = self.low_latency.as_ref() else {
            return false;
        };
        let Some(vk_sc) = swapchain.and_then(|sc| self.swapchain.raw_swapchain(sc)) else {
            return false;
        };
        let value = ll.sleep_counter.fetch_add(1, Ordering::Relaxed) + 1;
        let info = vk::LatencySleepInfoNV::default()
            .signal_semaphore(ll.sleep_sem)
            .value(value);
        let res = unsafe { (ll.sleep)(self.device.raw.handle(), vk_sc, &info) };
        if res != vk::Result::SUCCESS {
            return false;
        }
        let sems = [ll.sleep_sem];
        let vals = [value];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        unsafe { self.device.raw.wait_semaphores(&wait_info, u64::MAX) }.is_ok()
    }

    pub fn reflex_set_marker(
        &self,
        swapchain: Option<SwapchainHandle>,
        frame_id: u64,
        kind: LatencyMarkerKind,
    ) -> bool {
        let Some(ll) = self.low_latency.as_ref() else {
            return false;
        };
        let Some(vk_sc) = swapchain.and_then(|sc| self.swapchain.raw_swapchain(sc)) else {
            return false;
        };
        let marker = match kind {
            LatencyMarkerKind::SimulationStart => vk::LatencyMarkerNV::SIMULATION_START,
            LatencyMarkerKind::SimulationEnd => vk::LatencyMarkerNV::SIMULATION_END,
            LatencyMarkerKind::SubmitStart => vk::LatencyMarkerNV::RENDERSUBMIT_START,
            LatencyMarkerKind::SubmitEnd => vk::LatencyMarkerNV::RENDERSUBMIT_END,
            LatencyMarkerKind::PresentStart => vk::LatencyMarkerNV::PRESENT_START,
            LatencyMarkerKind::PresentEnd => vk::LatencyMarkerNV::PRESENT_END,
        };
        let info = vk::SetLatencyMarkerInfoNV::default()
            .present_id(frame_id)
            .marker(marker);
        unsafe { (ll.set_marker)(self.device.raw.handle(), vk_sc, &info) };
        true
    }
}

impl Drop for UpscaleManager {
    fn drop(&mut self) {
        let live_upscalers = self
            .upscalers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain_all();
        let live_framegens = self
            .framegens
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain_all();

        if let Some(ngx) = self.ngx.take() {
            if ngx.initialized {
                self.device.wait_idle();
                let _guard = ngx.lock.lock().unwrap_or_else(|e| e.into_inner());
                for state in live_upscalers {
                    unsafe {
                        let _ = (ngx.release)(state.handle);
                        let _ = (ngx.destroy)(state.params);
                    }
                }
                for state in live_framegens {
                    unsafe {
                        let _ = (ngx.release)(state.handle);
                        let _ = (ngx.destroy)(state.params);
                    }
                }
                let mut rem = 0u32;
                let _ = unsafe { (ngx.shutdown1)(self.device.raw.handle(), &mut rem) };
            }
        }

        if let Some(ll) = self.low_latency.take() {
            unsafe {
                self.device.raw.destroy_semaphore(ll.sleep_sem, None);
            }
        }
    }
}

fn probe_ngx(device: &VkDevice) -> (Option<NgxRuntime>, Option<String>) {
    if std::env::var("LARP_UPSCALER").ok().as_deref() == Some("off") {
        return (None, Some("disabled via LARP_UPSCALER=off".into()));
    }
    if !device.caps.is_nvidia {
        return (None, Some("non-NVIDIA Vulkan device".into()));
    }
    let Some(lib) = load_ngx_library() else {
        return (None, Some("libnvidia-ngx.so.1 not found".into()));
    };
    match NgxRuntime::init(lib, device) {
        Ok(rt) => {
            let reason = rt.dlss_reason.clone();
            (Some(rt), reason)
        }
        Err(reason) => (None, Some(reason)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;
    use larp_gpu_abi::HostBackend;

    #[test]
    fn ngx_probe_live_caps() {
        let (inst_exts, dev_exts) = query_ngx_required_extensions();
        eprintln!("NGX required inst exts: {:?}", inst_exts);
        eprintln!("NGX required dev exts: {:?}", dev_exts);
        let backend = VulkanBackend::new(WindowSurfaceDesc::Headless)
            .expect("headless VulkanBackend init failed");
        let up_caps = backend.upscaler_prepare();
        let fg_caps = backend.framegen_caps();
        eprintln!("upscaler_prepare() => {:?}", up_caps);
        eprintln!("framegen_caps() => {:?}", fg_caps);
        assert!(
            up_caps.dlss || up_caps.reason.is_some(),
            "upscaler_prepare must either enable dlss or report a reason"
        );
        assert!(
            fg_caps.dlss_max_generated > 0 || fg_caps.reason.is_some(),
            "framegen_caps must either report max_generated > 0 or a reason"
        );
    }
}


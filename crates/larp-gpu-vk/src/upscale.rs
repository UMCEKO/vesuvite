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

mod manager;
mod ngx;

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
mod tests;

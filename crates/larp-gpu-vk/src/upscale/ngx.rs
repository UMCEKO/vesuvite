use super::*;

impl LowLatency2 {
    pub(super) fn load(device: &VkDevice) -> Option<Self> {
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

impl NgxRuntime {
    pub(super) fn init(lib: libloading::Library, device: &VkDevice) -> Result<Self, String> {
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

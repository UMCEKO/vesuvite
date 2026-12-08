use super::*;

pub(super) fn pick_graphics_family(families: &[vk::QueueFamilyProperties]) -> Option<u32> {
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

pub(super) fn pick_dedicated_transfer_family(families: &[vk::QueueFamilyProperties]) -> Option<u32> {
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

pub(super) fn allow_dedicated_copy_queue(is_amd: bool, env_val: Option<&str>) -> bool {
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

pub(super) fn pick_copy_queue(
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

pub(super) fn pick_optical_flow_family(families: &[vk::QueueFamilyProperties]) -> Option<u32> {
    families
        .iter()
        .enumerate()
        .find(|(_, f)| f.queue_count > 0 && f.queue_flags.contains(vk::QueueFlags::OPTICAL_FLOW_NV))
        .map(|(i, _)| i as u32)
}

pub(super) fn has_ext(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter()
        .any(|e| e.extension_name_as_c_str().ok() == Some(name))
}

pub(crate) fn parse_default_on_env(val: Option<&str>) -> bool {
    let Some(v) = val else {
        return true;
    };
    let t = v.trim();
    !(t == "0"
        || t.eq_ignore_ascii_case("false")
        || t.eq_ignore_ascii_case("off")
        || t.eq_ignore_ascii_case("no"))
}

pub(super) fn parse_maint8_env(val: Option<&str>) -> bool {
    parse_default_on_env(val)
}

pub(super) fn parse_pipeline_binary_env(val: Option<&str>) -> bool {
    parse_default_on_env(val)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PipelineBinaryPlan {
    pub enable: bool,
    pub disable_internal_cache: bool,
}

// disableInternalCache may only be set when the driver reports internal cache control (VUID 09602).
pub(super) fn pipeline_binary_decision(
    env_on: bool,
    has_ext: bool,
    has_feature: bool,
    maint5_enabled: bool,
    caps: PipelineBinaryCaps,
) -> PipelineBinaryPlan {
    let enable = env_on && has_ext && has_feature && maint5_enabled && !caps.prefers_internal_cache;
    PipelineBinaryPlan {
        enable,
        disable_internal_cache: enable && caps.internal_cache_control,
    }
}

// Both the EDS3 bit and VK_EXT_depth_clip_enable's depth_clip_enable are required (vkCmdSetDepthClipEnableEXT-09423).
pub(crate) fn eds3_caps(
    ext: bool,
    queried: &vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'_>,
    depth_clip_feature: bool,
    env_on: bool,
) -> Eds3Caps {
    let active = ext && env_on;
    Eds3Caps {
        depth_clip: active
            && depth_clip_feature
            && queried.extended_dynamic_state3_depth_clip_enable == vk::TRUE,
        polygon_mode: active && queried.extended_dynamic_state3_polygon_mode == vk::TRUE,
    }
}

// FAIL_ON_PIPELINE_COMPILE_REQUIRED needs pipelineCreationCacheControl (GPCI-02878).
pub(crate) fn smi_enabled(ext: bool, feature: bool, pcc: bool, env_on: bool) -> bool {
    ext && feature && pcc && env_on
}

pub(crate) fn gpl_lto_enabled(gpl_enabled: bool, env_on: bool) -> bool {
    gpl_enabled && env_on
}

pub fn parse_desc_buffer_env(val: Option<&str>) -> bool {
    let Some(v) = val else {
        return false;
    };
    let t = v.trim();
    t == "1"
        || t.eq_ignore_ascii_case("true")
        || t.eq_ignore_ascii_case("on")
        || t.eq_ignore_ascii_case("yes")
}

pub(super) fn vk_err(op: &str, err: vk::Result) -> BackendError {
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

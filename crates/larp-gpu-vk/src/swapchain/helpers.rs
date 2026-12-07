use super::*;

pub(super) fn pick_surface_format(
    formats: &[vk::SurfaceFormatKHR],
    dxgi_format: DxgiFormat,
    hdr10: bool,
) -> vk::SurfaceFormatKHR {
    let desired_fmt = match dxgi_to_vk_format(dxgi_format, false) {
        vk::Format::UNDEFINED => vk::Format::B8G8R8A8_UNORM,
        other => other,
    };
    let desired_cs = if hdr10 {
        vk::ColorSpaceKHR::HDR10_ST2084_EXT
    } else {
        vk::ColorSpaceKHR::SRGB_NONLINEAR
    };
    if let Some(&sf) = formats
        .iter()
        .find(|sf| sf.format == desired_fmt && sf.color_space == desired_cs)
    {
        return sf;
    }
    if hdr10
        && let Some(&sf) = formats.iter().find(|sf| {
            sf.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT
                && matches!(
                    sf.format,
                    vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32
                )
        })
    {
        return sf;
    }
    if let Some(&sf) = formats
        .iter()
        .find(|sf| sf.format == desired_fmt && sf.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
    {
        return sf;
    }
    if let Some(&sf) = formats.iter().find(|sf| {
        sf.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            && matches!(
                sf.format,
                vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
            )
    }) {
        return sf;
    }
    formats.first().copied().unwrap_or(vk::SurfaceFormatKHR {
        format: desired_fmt,
        color_space: desired_cs,
    })
}

pub(super) fn pick_present_mode(modes: &[vk::PresentModeKHR]) -> vk::PresentModeKHR {
    if std::env::var("LARP_TEARING").ok().as_deref() == Some("1")
        && modes.contains(&vk::PresentModeKHR::IMMEDIATE)
    {
        return vk::PresentModeKHR::IMMEDIATE;
    }
    if modes.contains(&vk::PresentModeKHR::MAILBOX) {
        return vk::PresentModeKHR::MAILBOX;
    }
    vk::PresentModeKHR::FIFO
}

pub(super) fn pick_extent(caps: &vk::SurfaceCapabilitiesKHR, width: u32, height: u32) -> vk::Extent2D {
    let w = width.max(1);
    let h = height.max(1);
    if caps.current_extent.width != u32::MAX && caps.current_extent.width > 0 {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: w.clamp(
                caps.min_image_extent.width.max(1),
                caps.max_image_extent.width.max(1),
            ),
            height: h.clamp(
                caps.min_image_extent.height.max(1),
                caps.max_image_extent.height.max(1),
            ),
        }
    }
}

pub(super) fn vk_err(op: &str, err: vk::Result) -> BackendError {
    match err {
        vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
            BackendError::OutOfMemory(format!("{op} failed: {err:?}"))
        }
        vk::Result::ERROR_DEVICE_LOST => BackendError::DeviceLost(format!("{op} failed: {err:?}")),
        _ => BackendError::Driver {
            code: err.as_raw() as i64,
            message: format!("{op} failed: {err:?}"),
        },
    }
}

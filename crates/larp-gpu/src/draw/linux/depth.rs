#[allow(unused_imports)]
use super::*;

pub(super) const RENDER_TARGET: u32 = 0x4;
pub(super) const DEPTH_WRITE: u32 = 0x10;
pub(super) const DEPTH_READ: u32 = 0x20;

pub(super) fn linux_depth_state(
    backend: &dyn larp_gpu_abi::HostBackend,
    image: larp_gpu_abi::ImageId,
    desc: Option<&larp_gpu_abi::DsvDesc>,
) -> u32 {
    const ONE_PLANE: [u32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.format.0 == 0 { backend.image_desc(image).format.0 } else { desc.format.0 };
    let mut needed = 1u32;
    if !ONE_PLANE.contains(&format) {
        needed |= 2;
    }
    if desc.flags & needed == needed { DEPTH_READ } else { DEPTH_WRITE }
}

pub(crate) fn viewports(list: &HostList, viewports: &[Viewport]) {
    if let Some(backend) = crate::backend::backend() {
        backend.cmd_set_viewports(list.list, viewports);
    }
}

pub(crate) fn scissors(list: &HostList, rects: &[Rect]) {
    if let Some(backend) = crate::backend::backend() {
        backend.cmd_set_scissors(list.list, rects);
    }
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    if let Some(backend) = crate::backend::backend() {
        backend.cmd_set_blend_factor(list.list, factor.copied().unwrap_or([0.0; 4]));
    }
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    if let Some(backend) = crate::backend::backend() {
        backend.cmd_set_stencil_ref(list.list, reference);
    }
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    if let Some(backend) = crate::backend::backend() {
        if backend.capabilities().depth_bounds {
            backend.cmd_set_depth_bounds(list.list, min, max);
        }
    }
}

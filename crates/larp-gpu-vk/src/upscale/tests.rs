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

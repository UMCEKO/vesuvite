//! Process-wide HostBackend registration seam.

use std::sync::OnceLock;

use larp_gpu_abi::HostBackend;

static BACKEND: OnceLock<&'static dyn HostBackend> = OnceLock::new();

pub fn install_backend(backend: Box<dyn HostBackend>) {
    let leaked: &'static dyn HostBackend = Box::leak(backend);
    let _ = BACKEND.set(leaked);
}

pub fn backend() -> Option<&'static dyn HostBackend> {
    BACKEND.get().copied()
}

pub fn require_backend() -> &'static dyn HostBackend {
    BACKEND
        .get()
        .copied()
        .expect("HostBackend not installed via larp_gpu::install_backend")
}

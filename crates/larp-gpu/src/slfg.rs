//! DLSS Frame Generation and Reflex through NVIDIA Streamline: the second
//! frame generation backend, ported from Darner (`darner-gpu::streamline`,
//! its Linux/NVIDIA fork "ultimate"), where it is the path that shows
//! generated frames under Proton.
//!
//! `LARP_FG_BACKEND` picks the backend of DLSS frame generation:
//!
//! - `streamline` (opt-in, never the default): Streamline's `sl.interposer.dll`
//!   and its plugins (`sl.dlss_g.dll`, `sl.reflex.dll`, `sl.pcl.dll`,
//!   `sl.common.dll`, `nvngx_dlssg.dll`) are loaded from a folder
//!   ([`dir`]) when the host device is made; the direct queue is made through
//!   Streamline's device proxy and the swap chain through its DXGI factory
//!   proxy, so the swap chain is Streamline's and DLSS-G generates and paces
//!   the frames itself at each of our presents. Every present is tagged with
//!   the copies of the frame's depth and motion vectors that
//!   [`crate::dlssfg`] takes at the title's upscaler dispatch, and with
//!   constants made from the same camera. Reflex's sleep and PCL markers
//!   ([`crate::reflex`]) go through Streamline (DLSS-G needs them).
//! - `ngx` (the default, on Windows and under Wine alike): larp's own path, NGX's frame generation
//!   evaluated by the layer and paced by its own thread ([`crate::dlssfg`]).
//!
//! `LARP_STREAMLINE_DIR` names the folder; without it the first of
//! `<exe>\streamline` and `<exe>\dlss` that
//! holds `sl.interposer.dll`. `LARP_STREAMLINE_VERIFY=0` skips the
//! signature check of the interposer. `LARP_STREAMLINE_LOG=<folder>`:
//! Streamline's own verbose log there. `LARP_SL_BUFFERS` (2..8, default 4):
//! back buffers of the swap chain while Streamline owns it.
//!
//! How many frames are generated follows the layer's frame generation
//! setting (its menu: 2x to 6x), within what DLSS-G says this card gives.
//! Anything missing leaves our plain present as it was, with a warning.
//!
//! With MFG Unlocker asked for (`LARP_MFG_UNLOCKER`), `LARP_FG_BACKEND` not
//! set and Streamline's files found ([`find_runtime`]), `larp run` picks
//! this backend itself ([`prefer`]): the unlocker lets DLSS frame generation
//! through only once Streamline has started (`slInit`, `slSetD3DDevice`),
//! and refuses every creation on the `ngx` path (`0xBAD00001`).
//!
//! Without `LARP_FG_BACKEND=streamline` (or that pick) nothing of this module runs:
//! [`init`] is not called, nothing is loaded, and every hook in
//! `crate::host`, `crate::dlssfg` and `crate::reflex` sees it as off.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub(crate) mod abi;

#[cfg(windows)]
pub use imp::{MissingFile, backend_streamline, dir, find_runtime, prefer, shown_per_frame};
#[cfg(windows)]
pub(crate) use imp::{
    after_present, before_present, buffers, device_made, init, line, live, pcl_marker, ready, reflex_ready, reflex_set,
    reflex_sleep, resizing, status, swap_chain_factory, swap_chain_made,
};

#[cfg(not(windows))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingFile {
    pub file: &'static str,
    pub searched: Vec<std::path::PathBuf>,
}

#[cfg(not(windows))]
pub fn backend_streamline() -> bool {
    false
}

#[cfg(not(windows))]
pub fn prefer() {}

#[cfg(not(windows))]
pub fn dir() -> Option<std::path::PathBuf> {
    None
}

#[cfg(not(windows))]
pub fn find_runtime() -> Result<std::path::PathBuf, MissingFile> {
    Err(MissingFile { file: "sl.interposer.dll", searched: Vec::new() })
}

#[cfg(not(windows))]
pub fn shown_per_frame() -> u32 {
    1
}

#[cfg(not(windows))]
pub(crate) fn live() -> bool {
    false
}

#[cfg(not(windows))]
pub(crate) fn reflex_ready() -> bool {
    false
}

#[cfg(not(windows))]
pub(crate) fn reflex_set(_mode: u32) -> i32 {
    -1
}

#[cfg(not(windows))]
pub(crate) fn reflex_sleep(_frame: u64) -> i32 {
    -1
}

#[cfg(not(windows))]
pub(crate) fn pcl_marker(_frame: u64, _kind: u32) -> i32 {
    -1
}

#[cfg(not(windows))]
pub(crate) fn status() -> Option<String> {
    None
}

#[cfg(not(windows))]
#[allow(dead_code)]
pub(crate) fn line(_frames: f64) {}

#[cfg(windows)]
mod imp;

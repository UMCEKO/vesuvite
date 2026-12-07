//! The host GPU: one D3D12 device, two queues (`crate::queues`: the title's
//! graphics queue and the layer's own work on one, the title's compute
//! queues on the other), and a window to present on.
//!
//! Submissions are sent ahead and land on a thread of their own ([`late`]);
//! in the timing run every submission is waited for, so CPU and GPU never
//! overlap there.

#[cfg(windows)]
pub use win::{
    alt_enter, on_alt_enter, on_every_report, on_failure, on_frame_thread, on_report, on_wine, set_borderless,
};
#[cfg(windows)]
pub(crate) use win::*;

#[cfg(target_os = "linux")]
pub use linux::{
    alt_enter, on_alt_enter, on_every_report, on_failure, on_frame_thread, on_report, on_wine, set_borderless,
};
#[cfg(target_os = "linux")]
pub(crate) use linux::*;

#[cfg(windows)]
mod win;

#[cfg(target_os = "linux")]
mod linux;

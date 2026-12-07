//! Native Linux Vulkan 1.4 HostBackend implementation.

#[cfg(target_os = "linux")]
pub mod cmd;
#[cfg(target_os = "linux")]
pub mod descriptors;
#[cfg(target_os = "linux")]
pub mod device;
#[cfg(target_os = "linux")]
pub mod diag;
#[cfg(target_os = "linux")]
pub mod handles;
#[cfg(target_os = "linux")]
pub mod instance;
#[cfg(target_os = "linux")]
pub mod memory;
#[cfg(target_os = "linux")]
pub mod pipeline;
#[cfg(target_os = "linux")]
pub mod prof;
#[cfg(target_os = "linux")]
pub mod resource;
#[cfg(target_os = "linux")]
pub mod rt;
#[cfg(target_os = "linux")]
pub mod shaders;
#[cfg(target_os = "linux")]
pub mod swapchain;
#[cfg(target_os = "linux")]
pub mod timing;
#[cfg(target_os = "linux")]
pub mod upscale;
#[cfg(target_os = "linux")]
pub mod vk_backend;

#[cfg(target_os = "linux")]
pub use vk_backend::VulkanBackend;

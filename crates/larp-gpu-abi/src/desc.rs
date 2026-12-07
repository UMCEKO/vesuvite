use crate::format::{DxgiFormat, SampleDesc};
use crate::handles::{BufferId, ImageId};

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ResourceDesc {
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: DxgiFormat,
    pub sample_desc: SampleDesc,
    pub layout: u32,
    pub flags: u32,
}
const _: () = assert!(size_of::<ResourceDesc>() == 56);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct HeapProperties {
    pub heap_type: u32,
    pub cpu_page_property: u32,
    pub memory_pool_preference: u32,
    pub creation_node_mask: u32,
    pub visible_node_mask: u32,
}
const _: () = assert!(size_of::<HeapProperties>() == 20);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct HeapDesc {
    pub size_in_bytes: u64,
    pub properties: HeapProperties,
    pub alignment: u64,
    pub flags: u32,
}
const _: () = assert!(size_of::<HeapDesc>() == 48);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Viewport {
    pub top_left_x: f32,
    pub top_left_y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}
const _: () = assert!(size_of::<Viewport>() == 24);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}
const _: () = assert!(size_of::<Rect>() == 16);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Box3d {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}
const _: () = assert!(size_of::<Box3d>() == 24);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct SubresourceFootprint {
    pub format: DxgiFormat,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}
const _: () = assert!(size_of::<SubresourceFootprint>() == 20);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct PlacedSubresourceFootprint {
    pub offset: u64,
    pub footprint: SubresourceFootprint,
}
const _: () = assert!(size_of::<PlacedSubresourceFootprint>() == 32);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TextureCopyLocation {
    SubresourceIndex {
        image: ImageId,
        subresource: u32,
    },
    PlacedFootprint {
        buffer: BufferId,
        footprint: PlacedSubresourceFootprint,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TextureCopyRegion {
    pub dst: TextureCopyLocation,
    pub dst_xyz: [u32; 3],
    pub src: TextureCopyLocation,
    pub src_box: Option<Box3d>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ClearValue {
    Color {
        format: DxgiFormat,
        rgba: [f32; 4],
    },
    DepthStencil {
        format: DxgiFormat,
        depth: f32,
        stencil: u8,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(usize)]
pub enum MemoryPool {
    Streamed = 0,
    Textures = 1,
    Copies = 2,
    FedHeap = 3,
    Geometry = 4,
    RayTracing = 5,
    Bind = 6,
    FrameGen = 7,
    Sharpen = 8,
    Upload = 9,
    ReadBack = 10,
    Diagnostics = 11,
    AliasPool = 12,
}

impl MemoryPool {
    pub const COUNT: usize = 13;
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum MemoryKind {
    Card = 0,
    Upload = 1,
    ReadBack = 2,
    Shared = 3,
    CardMapped = 4,
    /// Host-visible device-local ReBAR upload memory; falls back to `Upload` when unavailable or < 1 GiB.
    UploadCard = 5,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(usize)]
pub enum QueueKind {
    Graphics = 0,
    Compute = 1,
    Copy = 2,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum QueryKind {
    Occlusion,
    BinaryOcclusion,
    Timestamp,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DescHeapKind {
    View,
    Sampler,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DescHeapInfo {
    pub gpu_base: u64,
    pub descriptor_stride: u32,
    pub count: u32,
    pub kind: DescHeapKind,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct VideoMemoryInfo {
    pub local_budget: u64,
    pub local_usage: u64,
    pub local_avail_res: u64,
    pub local_cur_res: u64,
    pub non_local_budget: u64,
    pub non_local_usage: u64,
    pub non_local_avail_res: u64,
    pub non_local_cur_res: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum ShaderTarget {
    #[default]
    Dxil,
    Spirv,
}

#[derive(Clone, Copy, Debug)]
pub struct DeviceCapabilities {
    pub shader_target: ShaderTarget,
    pub mesh_shaders: bool,
    pub depth_bounds: bool,
    pub raytracing_tier: u32,
    pub tiled_resources_tier: u32,
    pub relaxed_format_casting: bool,
    pub byte_offset_views: bool,
    pub max_wave_size: u32,
    pub view_heap_limit: u32,
    pub is_amd: bool,
    pub is_nvidia: bool,
    pub is_lavapipe: bool,
    pub timestamp_period_ns: f32,
    pub supports_descriptor_buffer: bool,
    pub supports_hdr10: bool,
    pub supports_dlss: bool,
    pub supports_dlss_fg: bool,
    pub supports_low_latency: bool,
    pub max_compute_work_group_count: [u32; 3],
}

impl Default for DeviceCapabilities {
    fn default() -> Self {
        Self {
            shader_target: ShaderTarget::Dxil,
            mesh_shaders: false,
            depth_bounds: false,
            raytracing_tier: 0,
            tiled_resources_tier: 0,
            relaxed_format_casting: false,
            byte_offset_views: false,
            max_wave_size: 0,
            view_heap_limit: 0,
            is_amd: false,
            is_nvidia: false,
            is_lavapipe: false,
            timestamp_period_ns: 0.0,
            supports_descriptor_buffer: false,
            supports_hdr10: false,
            supports_dlss: false,
            supports_dlss_fg: false,
            supports_low_latency: false,
            max_compute_work_group_count: [65535, 65535, 65535],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct StreamedAllocInfo {
    pub bytes: u64,
    pub how: u32,
    pub saved: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct StreamedStats {
    pub heaps_bytes: u64,
    pub taken_bytes: u64,
    pub block_count: u64,
    pub pooled_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct VertexBufferView {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
    pub stride_in_bytes: u32,
}
const _: () = assert!(size_of::<VertexBufferView>() == 16);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct IndexBufferView {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
    pub format: DxgiFormat,
}
const _: () = assert!(size_of::<IndexBufferView>() == 16);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_capabilities_default_workgroup_count() {
        let caps = DeviceCapabilities::default();
        assert_eq!(caps.max_compute_work_group_count, [65535, 65535, 65535]);
        assert_eq!(caps.shader_target, ShaderTarget::Dxil);
        assert_eq!(MemoryKind::UploadCard as u8, 5);
    }
}

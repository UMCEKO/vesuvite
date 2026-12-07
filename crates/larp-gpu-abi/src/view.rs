use crate::format::DxgiFormat;
use crate::handles::BufferId;

#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ComponentMapping(pub u32);
const _: () = assert!(size_of::<ComponentMapping>() == 4);

impl ComponentMapping {
    pub const DEFAULT: Self = Self(5768);

    #[inline]
    pub const fn from_rgba(r: u32, g: u32, b: u32, a: u32) -> Self {
        Self((r & 7) | ((g & 7) << 3) | ((b & 7) << 6) | ((a & 7) << 9) | (1 << 12))
    }
}

impl Default for ComponentMapping {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct CbvDesc {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
}
const _: () = assert!(size_of::<CbvDesc>() == 16);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct BufferSrvDesc {
    pub format: DxgiFormat,
    pub first_element: u64,
    pub num_elements: u32,
    pub structure_byte_stride: u32,
    pub flags: u32,
    pub byte_offset: u64,
}

#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct ImageSrvDesc {
    pub format: DxgiFormat,
    pub dimension: u32,
    pub component_mapping: ComponentMapping,
    pub most_detailed_mip: u32,
    pub mip_levels: u32,
    pub first_array_slice: u32,
    pub array_size: u32,
    pub plane_slice: u32,
    pub resource_min_lod_clamp: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct BufferUavDesc {
    pub format: DxgiFormat,
    pub first_element: u64,
    pub num_elements: u32,
    pub structure_byte_stride: u32,
    pub counter_offset_in_bytes: u64,
    pub flags: u32,
    pub counter_buffer: Option<BufferId>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ImageUavDesc {
    pub format: DxgiFormat,
    pub dimension: u32,
    pub mip_slice: u32,
    pub first_array_slice: u32,
    pub array_size: u32,
    pub plane_slice: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct RtvDesc {
    pub format: DxgiFormat,
    pub dimension: u32,
    pub mip_slice: u32,
    pub first_array_slice: u32,
    pub array_size: u32,
    pub plane_slice: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct DsvDesc {
    pub format: DxgiFormat,
    pub dimension: u32,
    pub flags: u32,
    pub mip_slice: u32,
    pub first_array_slice: u32,
    pub array_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SamplerDesc {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: [f32; 4],
    pub min_lod: f32,
    pub max_lod: f32,
}
const _: () = assert!(size_of::<SamplerDesc>() == 52);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct StaticSamplerDesc {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub shader_register: u32,
    pub register_space: u32,
    pub shader_visibility: u32,
}
const _: () = assert!(size_of::<StaticSamplerDesc>() == 52);

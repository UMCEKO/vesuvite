use crate::handles::{BufferId, HeapId, ImageId};

#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct BarrierSync(pub u32);
const _: () = assert!(size_of::<BarrierSync>() == 4);

impl BarrierSync {
    pub const NONE: Self = Self(0);
    pub const ALL: Self = Self(1 << 0);
    pub const DRAW: Self = Self(1 << 1);
    pub const INDEX_INPUT: Self = Self(1 << 2);
    pub const VERTEX_SHADING: Self = Self(1 << 3);
    pub const PIXEL_SHADING: Self = Self(1 << 4);
    pub const DEPTH_STENCIL: Self = Self(1 << 5);
    pub const RENDER_TARGET: Self = Self(1 << 6);
    pub const COMPUTE_SHADING: Self = Self(1 << 7);
    pub const RAYTRACING: Self = Self(1 << 8);
    pub const COPY: Self = Self(1 << 9);
    pub const RESOLVE: Self = Self(1 << 10);
    pub const EXECUTE_INDIRECT: Self = Self(1 << 11);
    pub const PREDICATION: Self = Self(1 << 11);
    pub const ALL_SHADING: Self = Self(1 << 12);
    pub const NON_PIXEL_SHADING: Self = Self(1 << 13);
    pub const EMIT_RTAS_POSTBUILD_INFO: Self = Self(1 << 14);
    pub const CLEAR_UNORDERED_ACCESS_VIEW: Self = Self(1 << 15);
    pub const BUILD_RTAS: Self = Self(1 << 23);
    pub const COPY_RTAS: Self = Self(1 << 24);
    pub const SPLIT: Self = Self(1 << 31);
}

#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct BarrierAccess(pub u32);
const _: () = assert!(size_of::<BarrierAccess>() == 4);

impl BarrierAccess {
    pub const COMMON: Self = Self(0);
    pub const VERTEX_BUFFER: Self = Self(1 << 0);
    pub const CONSTANT_BUFFER: Self = Self(1 << 1);
    pub const INDEX_BUFFER: Self = Self(1 << 2);
    pub const RENDER_TARGET: Self = Self(1 << 3);
    pub const UNORDERED_ACCESS: Self = Self(1 << 4);
    pub const DEPTH_STENCIL_WRITE: Self = Self(1 << 5);
    pub const DEPTH_STENCIL_READ: Self = Self(1 << 6);
    pub const SHADER_RESOURCE: Self = Self(1 << 7);
    pub const STREAM_OUTPUT: Self = Self(1 << 8);
    pub const INDIRECT_ARGUMENT: Self = Self(1 << 9);
    pub const PREDICATION: Self = Self(1 << 9);
    pub const COPY_DEST: Self = Self(1 << 10);
    pub const COPY_SOURCE: Self = Self(1 << 11);
    pub const RESOLVE_DEST: Self = Self(1 << 12);
    pub const RESOLVE_SOURCE: Self = Self(1 << 13);
    pub const RTAS_READ: Self = Self(1 << 14);
    pub const RTAS_WRITE: Self = Self(1 << 15);
    pub const SHADING_RATE_SOURCE: Self = Self(1 << 16);
    pub const NO_ACCESS: Self = Self(1 << 31);
}

#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct BarrierLayout(pub u32);
const _: () = assert!(size_of::<BarrierLayout>() == 4);

impl BarrierLayout {
    pub const UNDEFINED: Self = Self(u32::MAX);
    pub const COMMON: Self = Self(0);
    pub const PRESENT: Self = Self(0);
    pub const GENERIC_READ: Self = Self(1);
    pub const RENDER_TARGET: Self = Self(2);
    pub const UNORDERED_ACCESS: Self = Self(3);
    pub const DEPTH_STENCIL_WRITE: Self = Self(4);
    pub const DEPTH_STENCIL_READ: Self = Self(5);
    pub const SHADER_RESOURCE: Self = Self(6);
    pub const COPY_SOURCE: Self = Self(7);
    pub const COPY_DEST: Self = Self(8);
    pub const RESOLVE_SOURCE: Self = Self(9);
    pub const RESOLVE_DEST: Self = Self(10);
    pub const SHADING_RATE_SOURCE: Self = Self(11);
    pub const DIRECT_QUEUE_COMMON: Self = Self(18);
    pub const DIRECT_QUEUE_GENERIC_READ: Self = Self(19);
    pub const DIRECT_QUEUE_UNORDERED_ACCESS: Self = Self(20);
    pub const DIRECT_QUEUE_SHADER_RESOURCE: Self = Self(21);
    pub const DIRECT_QUEUE_COPY_SOURCE: Self = Self(22);
    pub const DIRECT_QUEUE_COPY_DEST: Self = Self(23);
    pub const COMPUTE_QUEUE_COMMON: Self = Self(24);
    pub const COMPUTE_QUEUE_GENERIC_READ: Self = Self(25);
    pub const COMPUTE_QUEUE_UNORDERED_ACCESS: Self = Self(26);
    pub const COMPUTE_QUEUE_SHADER_RESOURCE: Self = Self(27);
    pub const COMPUTE_QUEUE_COPY_SOURCE: Self = Self(28);
    pub const COMPUTE_QUEUE_COPY_DEST: Self = Self(29);
    pub const DISPLAYED: Self = Self(31);
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct SubresourceRange {
    pub index_or_first_mip_level: u32,
    pub num_mip_levels: u32,
    pub first_array_slice: u32,
    pub num_array_slices: u32,
    pub first_plane: u32,
    pub num_planes: u32,
}
const _: () = assert!(size_of::<SubresourceRange>() == 24);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct GlobalBarrier {
    pub sync: [u32; 2],
    pub access: [u32; 2],
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TextureBarrier {
    pub sync: [u32; 2],
    pub access: [u32; 2],
    pub layout: [u32; 2],
    pub image: ImageId,
    pub sub: [u32; 6],
    pub discard: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BufferBarrier {
    pub sync: [u32; 2],
    pub access: [u32; 2],
    pub buffer: BufferId,
    pub offset: u64,
    pub size: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LegacyBarrier {
    BufferTransition {
        buffer: BufferId,
        before: u32,
        after: u32,
    },
    ImageTransition {
        image: ImageId,
        subresource: u32,
        before: u32,
        after: u32,
    },
    Uav {
        buffer: Option<BufferId>,
    },
}

#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ResourceState(pub u32);
const _: () = assert!(size_of::<ResourceState>() == 4);

impl ResourceState {
    pub const COMMON: Self = Self(0);
    pub const VERTEX_AND_CONSTANT_BUFFER: Self = Self(0x1);
    pub const INDEX_BUFFER: Self = Self(0x2);
    pub const RENDER_TARGET: Self = Self(0x4);
    pub const UNORDERED_ACCESS: Self = Self(0x8);
    pub const DEPTH_WRITE: Self = Self(0x10);
    pub const DEPTH_READ: Self = Self(0x20);
    pub const NON_PIXEL_SHADER_RESOURCE: Self = Self(0x40);
    pub const PIXEL_SHADER_RESOURCE: Self = Self(0x80);
    pub const STREAM_OUT: Self = Self(0x100);
    pub const INDIRECT_ARGUMENT: Self = Self(0x200);
    pub const COPY_DEST: Self = Self(0x400);
    pub const COPY_SOURCE: Self = Self(0x800);
    pub const RESOLVE_DEST: Self = Self(0x1000);
    pub const RESOLVE_SOURCE: Self = Self(0x2000);
    pub const RAYTRACING_ACCELERATION_STRUCTURE: Self = Self(0x40_0000);
    pub const SHADING_RATE_SOURCE: Self = Self(0x100_0000);
    pub const GENERIC_READ: Self = Self(0x1 | 0x2 | 0x40 | 0x80 | 0x200 | 0x800);
    pub const ALL_SHADER_RESOURCE: Self = Self(0x40 | 0x80);
    pub const PRESENT: Self = Self(0);
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SparseBindOp {
    pub buffer: BufferId,
    pub tile_offset: u32,
    pub tile_count: u32,
    pub heap: Option<(HeapId, u32)>,
}

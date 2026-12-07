use crate::format::DxgiFormat;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum AccelStructLevel {
    TopLevel = 0,
    BottomLevel = 1,
}

#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct AccelStructBuildFlags(pub u32);
const _: () = assert!(size_of::<AccelStructBuildFlags>() == 4);

impl AccelStructBuildFlags {
    pub const NONE: Self = Self(0);
    pub const ALLOW_UPDATE: Self = Self(1 << 0);
    pub const ALLOW_COMPACTION: Self = Self(1 << 1);
    pub const PREFER_FAST_TRACE: Self = Self(1 << 2);
    pub const PREFER_FAST_BUILD: Self = Self(1 << 3);
    pub const MINIMIZE_MEMORY: Self = Self(1 << 4);
    pub const PERFORM_UPDATE: Self = Self(1 << 5);
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum AccelStructCopyMode {
    Clone = 0,
    Compact = 1,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct RtTriangleGeometry {
    pub transform_va: u64,
    pub index_format: DxgiFormat,
    pub vertex_format: DxgiFormat,
    pub index_count: u32,
    pub vertex_count: u32,
    pub index_buffer_va: u64,
    pub vertex_buffer_va: u64,
    pub vertex_stride: u64,
    pub flags: u32,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum AccelStructInputs {
    TopLevel {
        num_instances: u32,
        instance_descs_va: u64,
    },
    BottomLevel {
        geometries: Vec<RtTriangleGeometry>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct AccelStructPrebuildInfo {
    pub result_data_max_size: u64,
    pub scratch_data_size: u64,
    pub update_scratch_data_size: u64,
}

// Bit-identical to D3D12_RAYTRACING_INSTANCE_DESC and VkAccelerationStructureInstanceKHR.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RtInstanceDesc {
    pub transform: [[f32; 4]; 3],
    pub instance_id_and_mask: u32,
    pub sbt_offset_and_flags: u32,
    pub acceleration_structure: u64,
}
const _: () = assert!(size_of::<RtInstanceDesc>() == 64);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum RtPostbuildInfoKind {
    CompactedSize = 0,
    ToolsVisualization = 1,
    Serialization = 2,
    CurrentSize = 3,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct RtInstancesPassDesc {
    pub count: u32,
    pub entries: u32,
    pub bias: u32,
    pub src_va: u64,
    pub table_va: u64,
    pub copies_va: u64,
    pub out_va: u64,
    pub misses_va: u64,
    pub array_va: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct RtTrianglesPassDesc {
    pub triangles: u32,
    pub first: u32,
    pub geometry: u32,
    pub geometries: u32,
    pub format: u32,
    pub stride: u32,
    pub vertices: u32,
    pub vbias: u32,
    pub index_size: u32,
    pub ibias: u32,
    pub transform: u32,
    pub tbias: u32,
    pub threads: u32,
    pub vb_va: u64,
    pub ib_va: u64,
    pub tf_va: u64,
    pub out_va: u64,
}

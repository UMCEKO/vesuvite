use crate::desc::ShaderTarget;
use crate::format::{DxgiFormat, SampleDesc};
use crate::handles::BufferId;
use crate::view::StaticSamplerDesc;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct RenderTargetBlendDesc {
    pub blend_enable: i32,
    pub logic_op_enable: i32,
    pub src_blend: u32,
    pub dest_blend: u32,
    pub blend_op: u32,
    pub src_blend_alpha: u32,
    pub dest_blend_alpha: u32,
    pub blend_op_alpha: u32,
    pub logic_op: u32,
    pub render_target_write_mask: u8,
}
const _: () = assert!(size_of::<RenderTargetBlendDesc>() == 40);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct BlendDesc {
    pub alpha_to_coverage_enable: i32,
    pub independent_blend_enable: i32,
    pub render_target: [RenderTargetBlendDesc; 8],
}
const _: () = assert!(size_of::<BlendDesc>() == 328);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct RasterizerDesc {
    pub fill_mode: u32,
    pub cull_mode: u32,
    pub front_counter_clockwise: i32,
    pub depth_bias: i32,
    pub depth_bias_clamp: f32,
    pub slope_scaled_depth_bias: f32,
    pub depth_clip_enable: i32,
    pub multisample_enable: i32,
    pub antialiased_line_enable: i32,
    pub forced_sample_count: u32,
    pub conservative_raster: u32,
}
const _: () = assert!(size_of::<RasterizerDesc>() == 44);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct DepthStencilOpDesc {
    pub stencil_fail_op: u32,
    pub stencil_depth_fail_op: u32,
    pub stencil_pass_op: u32,
    pub stencil_func: u32,
}
const _: () = assert!(size_of::<DepthStencilOpDesc>() == 16);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct DepthStencilDesc {
    pub depth_enable: i32,
    pub depth_write_mask: u32,
    pub depth_func: u32,
    pub stencil_enable: i32,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub front_face: DepthStencilOpDesc,
    pub back_face: DepthStencilOpDesc,
}
const _: () = assert!(size_of::<DepthStencilDesc>() == 52);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct DepthStencilDesc1 {
    pub base: DepthStencilDesc,
    pub depth_bounds_test_enable: i32,
}
const _: () = assert!(size_of::<DepthStencilDesc1>() == 56);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct InputElementDesc {
    pub semantic_name: *const u8,
    pub semantic_index: u32,
    pub format: DxgiFormat,
    pub input_slot: u32,
    pub aligned_byte_offset: u32,
    pub input_slot_class: u32,
    pub instance_data_step_rate: u32,
}
#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<InputElementDesc>() == 32);

#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct InputElement {
    pub semantic_name: String,
    pub semantic_index: u32,
    pub format: DxgiFormat,
    pub input_slot: u32,
    pub aligned_byte_offset: u32,
    pub input_slot_class: u32,
    pub instance_data_step_rate: u32,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct RtFormatArray {
    pub rt_formats: [DxgiFormat; 8],
    pub num_render_targets: u32,
}
const _: () = assert!(size_of::<RtFormatArray>() == 36);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(u32)]
pub enum IndexStripCut {
    #[default]
    Disabled = 0,
    Ffff = 1,
    Ffffffff = 2,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(u32)]
pub enum PrimitiveTopologyType {
    #[default]
    Undefined = 0,
    Point = 1,
    Line = 2,
    Triangle = 3,
    Patch = 4,
    Rectangles = 19,
}

#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct PrimitiveTopology(pub u32);
const _: () = assert!(size_of::<PrimitiveTopology>() == 4);

impl PrimitiveTopology {
    pub const UNDEFINED: Self = Self(0);
    pub const POINTLIST: Self = Self(1);
    pub const LINELIST: Self = Self(2);
    pub const LINESTRIP: Self = Self(3);
    pub const TRIANGLELIST: Self = Self(4);
    pub const TRIANGLESTRIP: Self = Self(5);
    pub const LINELIST_ADJ: Self = Self(10);
    pub const LINESTRIP_ADJ: Self = Self(11);
    pub const TRIANGLELIST_ADJ: Self = Self(12);
    pub const TRIANGLESTRIP_ADJ: Self = Self(13);
    pub const RECTLIST: Self = Self(19);
    pub const QUADLIST: Self = Self(20);
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ShaderStage {
    Vertex,
    Pixel,
    Geometry,
    Compute,
    Mesh,
    Amplification,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompileScope {
    #[default]
    Default,
    Foreground,
    Prewarm,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ShaderBytecode {
    pub target: ShaderTarget,
    pub stage: ShaderStage,
    pub bytes: std::sync::Arc<[u8]>,
    pub hash: u64,
    pub required_subgroup_size: Option<u32>,
}

#[derive(Clone, PartialEq, Debug, Default)]
pub struct StageBindingSchema {
    pub user_data_dwords: u32,
    pub uses_bda_user_data: bool,
    pub root_cbv_slots: Vec<u32>,
    pub root_srv_slots: Vec<u32>,
    pub root_uav_slots: Vec<u32>,
    pub rtas_slots: Vec<u32>,
    pub uses_rt_instances: bool,
    pub static_samplers: Vec<StaticSamplerDesc>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct GraphicsPipelineDesc {
    pub vs: Option<ShaderBytecode>,
    pub ms: Option<ShaderBytecode>,
    pub ps: Option<ShaderBytecode>,
    pub gs: Option<ShaderBytecode>,
    pub stage0_schema: StageBindingSchema,
    pub ps_schema: StageBindingSchema,
    pub blend: BlendDesc,
    pub sample_mask: u32,
    pub rasterizer: RasterizerDesc,
    pub depth_stencil: DepthStencilDesc1,
    pub input_layout: Vec<InputElement>,
    pub strip_cut: IndexStripCut,
    pub topology_type: PrimitiveTopologyType,
    pub rt_formats: RtFormatArray,
    pub dsv_format: DxgiFormat,
    pub sample_desc: SampleDesc,
    pub quad_mask: Option<u8>,
    pub cache_key: u64,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ComputePipelineDesc {
    pub cs: ShaderBytecode,
    pub schema: StageBindingSchema,
    pub cache_key: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum IndirectKind {
    Draw,
    DrawIndexed,
    Dispatch,
    DispatchMesh,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct IndirectClampParams {
    pub kind: u32,
    pub stride: u32,
    pub records: u32,
    pub args_offset: u32,
    pub has_count: u32,
    pub count_offset: u32,
}
const _: () = assert!(size_of::<IndirectClampParams>() == 24);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct CardComparePassDesc {
    pub first: u32,
    pub skew: u32,
    pub size: u32,
    pub pieces: u32,
    pub out_at: u32,
    pub compare: u32,
    pub now_va: u64,
    pub hashes_va: u64,
    pub differs_va: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct CardFetchPassDesc {
    pub first: u32,
    pub skew: u32,
    pub size: u32,
    pub pieces: u32,
    pub out_at: u32,
    pub landed: u32,
    pub slots: u32,
    pub groups: u32,
    pub now_va: u64,
    pub differs_va: u64,
    pub table_va: u64,
    pub fetched_va: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ImportedRange {
    pub buffer: BufferId,
    pub gpu_va: u64,
    pub len: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct RetilePassDesc {
    pub src_va: u64,
    pub dst_va: u64,
    pub lut_va: u64,
    pub element_bytes: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
    pub depth_pitch: u32,
    pub base: u32,
    pub slab_bytes: u32,
    pub pitch_blocks: u32,
    pub align_log2: u32,
    pub block_log2: [u32; 3],
    pub tail: [u32; 3],
    pub thick: u32,
    pub linear: u32,
}

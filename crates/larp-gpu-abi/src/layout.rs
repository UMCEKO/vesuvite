pub const SET_BINDLESS: u32 = 0;
pub const BIND_SAMPLED_IMAGE: u32 = 0;
pub const BIND_STORAGE_IMAGE: u32 = 1;
pub const BIND_STORAGE_BUFFER: u32 = 2;
pub const BIND_UNIFORM_TEXEL: u32 = 3;
pub const BIND_SAMPLER_HEAP: u32 = 4;
pub const BIND_TLAS: u32 = 5;
pub const BIND_STORAGE_TEXEL: u32 = 6;

pub const SET_SAMPLERS_STAGE0: u32 = 1;
pub const SET_SAMPLERS_PS: u32 = 2;

pub const MAX_VIEW_SLOTS_PORTABLE: u32 = 1_000_000;
pub const MAX_VIEW_SLOTS_UNCAPPED: u32 = 1 << 21;
pub const MAX_SAMPLER_SLOTS: u32 = 2048;

pub const PUSH_CONSTANTS_SIZE: u32 = 128;
pub const INLINE_USER_DATA_CS: u32 = 28;
pub const INLINE_USER_DATA_GFX: u32 = 12;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct BdaBuffer {
    pub addr: u64,
    pub size_bytes: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<BdaBuffer>() == 16);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct GlobalBuffers {
    pub tables: BdaBuffer,
    pub shifts: BdaBuffer,
    pub memory: BdaBuffer,
    pub strides: BdaBuffer,
    pub rt_counts: BdaBuffer,
    pub faults: BdaBuffer,
    pub pool: BdaBuffer,
    pub zero_va: u64,
    pub sink_va: u64,
}
const _: () = assert!(size_of::<GlobalBuffers>() == 128);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct StageRootTableHeader {
    pub rtas_slots: [u32; 4],
    pub instances: [BdaBuffer; 4],
    pub user_data: BdaBuffer,
}
const _: () = assert!(size_of::<StageRootTableHeader>() == 96);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct PushConstantsCompute {
    pub globals_bda: u64,
    pub cs_root_bda: u64,
    pub cs_user_data: [u32; 28],
}
const _: () = assert!(size_of::<PushConstantsCompute>() == 128);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct PushConstantsGraphics {
    pub globals_bda: u64,
    pub stage0_root_bda: u64,
    pub ps_root_bda: u64,
    pub reserved: u64,
    pub stage0_user_data: [u32; 12],
    pub ps_user_data: [u32; 12],
}
const _: () = assert!(size_of::<PushConstantsGraphics>() == 128);

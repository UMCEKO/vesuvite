use std::collections::{HashMap, HashSet};

use crate::ShaderError;
use crate::native::HwStage;

use super::builder::encode_str;
use super::types::{
    ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP,
    BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE, BIND_STORAGE_TEXEL, BIND_TLAS, BIND_UNIFORM_TEXEL,
    GLOBAL_OFF_FAULTS, GLOBAL_OFF_MEMORY, GLOBAL_OFF_POOL, GLOBAL_OFF_RT_COUNTS, GLOBAL_OFF_SHIFTS,
    GLOBAL_OFF_SINK_VA, GLOBAL_OFF_STRIDES, GLOBAL_OFF_TABLES, MEM_MODEL_VULKAN, PC_OFF_CS_UD,
    PC_OFF_PS_UD, PC_OFF_STAGE0_UD, ROOT_OFF_INSTANCES, ROOT_OFF_RTAS_SLOTS, SET_BINDLESS,
    SET_SAMPLERS_PS, SET_SAMPLERS_STAGE0, SPIRV_MAGIC, SPIRV_VERSION_1_6, SpvId, cap, dec, dim,
    img_fmt, mem_op, op, storage,
};

const OP_TYPE_FORWARD_POINTER: u16 = 39;
const OP_COPY_MEMORY_SIZED: u16 = 64;
const OP_EMIT_STREAM_VERTEX: u16 = 220;
const OP_END_STREAM_PRIMITIVE: u16 = 221;
const OP_LIFETIME_START: u16 = 256;
const OP_LIFETIME_STOP: u16 = 257;
const OP_NO_LINE: u16 = 317;
const OP_MODULE_PROCESSED: u16 = 330;
const OP_EXECUTION_MODE_ID: u16 = 331;
const OP_DECORATE_ID: u16 = 332;
const OP_TERMINATE_INVOCATION: u16 = 4416;
const OP_DECORATE_STRING: u16 = 5632;
const OP_MEMBER_DECORATE_STRING: u16 = 5633;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockPhase {
    Vars,
    Phis,
    Body,
    AfterMerge(u16),
    Terminated,
}

#[derive(Clone)]
struct RawInst {
    opcode: u16,
    operands: Vec<u32>,
}

#[derive(Clone)]
enum TypeInfo {
    Bool,
    Int { width: u32, signed: bool },
    Pointer { _storage: u32, pointee: SpvId },
    RuntimeArray { elem: SpvId },
    Image { dim: u32, sampled: u32 },
    Sampler,
    Struct { fields: Vec<SpvId> },
    AccelerationStructure,
    Other,
}

#[derive(Clone, Copy)]
enum BdaSource {
    Global(u32),
    Root(u32),
}

struct RemapModule {
    generator: u32,
    next_id: SpvId,
    caps: Vec<RawInst>,
    cap_set: HashSet<u32>,
    exts: Vec<RawInst>,
    ext_set: HashSet<String>,
    ext_imports: Vec<RawInst>,
    mem_model: RawInst,
    entry_points: Vec<RawInst>,
    exec_modes: Vec<RawInst>,
    debug: Vec<RawInst>,
    annotations: Vec<RawInst>,
    globals: Vec<RawInst>,
    functions: Vec<RawInst>,
    ty_bool: Option<SpvId>,
    ty_u32: Option<SpvId>,
    ty_i32: Option<SpvId>,
    ty_u64: Option<SpvId>,
    ty_as: Option<SpvId>,
    ptr_cache: HashMap<(u32, SpvId), SpvId>,
    const_u32: HashMap<u32, SpvId>,
    const_i32: HashMap<i32, SpvId>,
    const_u64: HashMap<u64, SpvId>,
}

mod opcodes;
use self::opcodes::*;
mod check;
pub use self::check::validate_spirv;
mod util;
use self::util::*;
mod remap_module;
mod remap;
pub use self::remap::remap_dxc_spirv;
#[cfg(test)]
mod tests;

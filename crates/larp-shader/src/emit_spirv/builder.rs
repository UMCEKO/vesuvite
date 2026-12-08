use std::collections::{BTreeSet, HashMap};

use super::types::{
    ADDR_MODEL_LOGICAL, ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, BlockId, MEM_MODEL_GLSL450,
    MEM_MODEL_VULKAN, SPIRV_GENERATOR_MAGIC, SPIRV_MAGIC, SPIRV_VERSION_1_6, ScalarTy,
    SpirvCapabilities, SpvId, TypeKey, cap, dec, dim, img_fmt, loop_ctrl, mem_op, op, sel_ctrl,
    storage,
};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ConstKey {
    Bool(bool),
    U32(u32),
    I32(i32),
    U64(u64),
    F32(u32),
    F64(u64),
    Composite(SpvId, Vec<SpvId>),
}

pub(super) struct PhiNode {
    pub(super) id: SpvId,
    pub(super) res_ty: SpvId,
    pub(super) incoming: Vec<(SpvId, BlockId)>,
}

pub(super) struct BlockData {
    pub(super) phis: Vec<PhiNode>,
    pub(super) insts: Vec<u32>,
    pub(super) merge: Option<Vec<u32>>,
    pub(super) term: Option<Vec<u32>>,
    pub(super) succs: Vec<BlockId>,
}

pub struct SpvBuilder {
    pub(super) next_id: SpvId,
    exec_model: u32,
    addr_model: u32,
    mem_model: u32,
    main_id: SpvId,
    caps: BTreeSet<u32>,
    cap_flags: SpirvCapabilities,
    exts: BTreeSet<&'static str>,
    pub(super) glsl_ext_id: Option<SpvId>,
    exec_modes: Vec<(u32, Vec<u32>)>,
    interfaces: Vec<SpvId>,
    pub(super) names: Vec<u32>,
    pub(super) annotations: Vec<u32>,
    pub(super) globals: Vec<u32>,
    pub(super) helper_funcs: Vec<u32>,
    pub(super) fn_bda_load_ro_u32: Option<SpvId>,
    pub(super) fn_bda_load_rw_u32: Option<SpvId>,
    pub(super) fn_bda_store_u32: Option<SpvId>,
    pub(super) fn_bda_load_ro_vec: [Option<SpvId>; 3],
    pub(super) fn_bda_load_rw_vec: [Option<SpvId>; 3],
    pub(super) fn_bda_store_vec: [Option<SpvId>; 3],
    pub(super) local_vars: Vec<u32>,
    types: HashMap<TypeKey, SpvId>,
    consts: HashMap<ConstKey, SpvId>,
    u32_consts: HashMap<SpvId, u32>,
    undefs: HashMap<SpvId, SpvId>,
    pub(super) blocks: HashMap<BlockId, BlockData>,
    defs: HashMap<SpvId, (BlockId, SpvId)>,
}

mod setup;
mod type_keys;
mod constants;
mod block_ops;
mod demote;
#[cfg(test)]
mod demote_tests;
mod bda;
mod bda_vec;
mod finish;
mod inst;
use self::inst::*;
mod ops;
pub(super) use self::inst::encode_str;
pub(super) use self::ops::{for_each_id_operand, is_void_op};

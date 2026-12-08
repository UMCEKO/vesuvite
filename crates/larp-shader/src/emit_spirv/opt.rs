use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::OnceLock;

use super::builder::{SpvBuilder, for_each_id_operand, is_void_op};
use super::types::{BlockId, SpvId, builtin, dec, glsl_op, mem_op, op, storage};

const SSA_PHI_WORD_RATIO: usize = 2;
const SSA_MAX_TOTAL_INCOMING: usize = 1 << 17;

struct OptTables {
    val_ty: Vec<SpvId>,
    const_u32: Vec<Option<u32>>,
    const_u64: Vec<Option<u64>>,
    const_bool: Vec<Option<bool>>,
    is_local_var: Vec<bool>,
    is_decorated: Vec<bool>,
    is_u32_ty: Vec<bool>,
    is_i32_ty: Vec<bool>,
    is_u64_ty: Vec<bool>,
    alias: Vec<SpvId>,
    removed: Vec<bool>,
    def_bitcast: Vec<SpvId>,
    def_not: Vec<SpvId>,
}

struct DomTree {
    rpo: Vec<BlockId>,
    pos: HashMap<BlockId, usize>,
    idom: Vec<Option<usize>>,
    preds: Vec<Vec<usize>>,
    children: Vec<Vec<usize>>,
}

#[derive(Hash, PartialEq, Eq, Clone)]
struct GvnKey {
    opc: u16,
    ty: SpvId,
    non_uniform: bool,
    precise: bool,
    args: Vec<u32>,
}

struct GvnMemInfo {
    imm_ptr: Vec<bool>,
    imm_load_ptr: Vec<bool>,
    has_other_dec: Vec<bool>,
    global_var_sc: Vec<u32>,
    ptr_root: Vec<SpvId>,
}

struct DomWalkCtx<'a> {
    b: &'a mut SpvBuilder,
    t: &'a mut OptTables,
    dom: &'a DomTree,
    glsl_ext: Option<SpvId>,
    bda_ro_fns: [Option<SpvId>; 4],
    bda_load_fns: [Option<SpvId>; 8],
    is_non_uniform: Vec<bool>,
    has_other_dec: Vec<bool>,
    imm_ptr: Vec<bool>,
    imm_load_ptr: Vec<bool>,
    sb_load_ptr: Vec<bool>,
    ptr_root: Vec<SpvId>,
    def_and: Vec<(SpvId, SpvId)>,
    def_or: Vec<(SpvId, SpvId)>,
    gvn: HashMap<GvnKey, SpvId>,
    gvn_undo: Vec<(GvnKey, Option<SpvId>)>,
    facts: HashMap<SpvId, bool>,
    facts_undo: Vec<(SpvId, Option<bool>)>,
    changed: bool,
    branch_folded: bool,
}

mod helpers;
use self::helpers::*;
mod domtree;
mod dom_gvn;
use self::dom_gvn::*;
mod licm;
use self::licm::*;
mod simplify;
use self::simplify::*;
mod ssa;
use self::ssa::*;
mod pipeline;
pub(super) use self::helpers::opt_enabled;
pub(super) use self::pipeline::optimize;
#[cfg(test)]
use self::pipeline::optimize_with_ssa;

#[cfg(test)]
mod tests;

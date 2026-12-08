use std::collections::{HashMap, HashSet};

use super::builder::SpvBuilder;
use super::types::{BlockId, SpvId};

mod module;
mod rewrite;
#[cfg(test)]
mod tests;
mod varying;
mod wave_ops;

pub(super) type Why = &'static str;

pub(super) const NOT_KNOWN: Why = "lane pairs: a wave or thread operation the pairing does not know";
pub(super) const IN_REGION: Why = "lane pairs: a wave operation inside a per-lane branch";
pub(super) const LEAVES: Why = "lane pairs: a lane leaving the program inside a per-lane branch";
pub(super) const ENTERED: Why = "lane pairs: a per-lane branch entered from elsewhere";
pub(super) const JOINED: Why = "lane pairs: a per-lane branch joining other paths";
pub(super) const LOOPS: Why = "lane pairs: a per-lane loop";
pub(super) const MEMORY: Why = "lane pairs: thread-group memory";
pub(super) const REDUCTION: Why = "lane pairs: a wave reduction the pairing does not combine";
pub(super) const MALFORMED: Why = "lane pairs: the paired module is not well formed";

pub(super) struct Inst {
    pub opc: u16,
    pub words: Vec<u32>,
    pub result: Option<SpvId>,
    pub ty: Option<SpvId>,
}

pub(super) struct View {
    pub insts: HashMap<BlockId, Vec<Inst>>,
    pub defs: HashMap<SpvId, (BlockId, usize)>,
    pub builtin_of: HashMap<SpvId, u32>,
    pub decorations: HashMap<SpvId, Vec<Vec<u32>>>,
    pub fn_vars: HashSet<SpvId>,
    pub wg_vars: HashSet<SpvId>,
    pub preds: HashMap<BlockId, Vec<BlockId>>,
    pub var_elem_ty: HashMap<SpvId, SpvId>,
    pub var_ptr_ty: HashMap<SpvId, SpvId>,
    pub const_u32: HashMap<SpvId, u32>,
    pub const_bool: HashMap<SpvId, bool>,
    pub type_of: HashMap<SpvId, SpvId>,
}

pub(super) struct Facts {
    pub var: HashSet<SpvId>,
    pub var_fn_vars: HashSet<SpvId>,
    pub head: HashMap<BlockId, BlockId>,
    pub join: HashMap<BlockId, BlockId>,
}

pub(super) struct Pairing<'b> {
    pub b: &'b mut SpvBuilder,
    pub v: View,
    pub f: Facts,
    pub map: HashMap<SpvId, [SpvId; 2]>,
    pub var_b: HashMap<SpvId, SpvId>,
    pub lane: [SpvId; 2],
    pub flat: [SpvId; 2],
    pub wave: SpvId,
    pub later: Vec<(SpvId, usize)>,
    pub group: [u32; 3],
}

pub(super) fn pair_lanes(
    b: &mut SpvBuilder,
    order: &mut Vec<BlockId>,
    group: [u32; 3],
) -> Result<(), Why> {
    let view = module::read_view(b, order)?;
    let facts = varying::analyze(b, &view, order)?;
    Pairing::run(b, view, facts, order, group)
}

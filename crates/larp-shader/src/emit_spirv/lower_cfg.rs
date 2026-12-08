use std::collections::{BTreeSet, HashMap, HashSet};

use crate::emit::lower::LOOP_LIMIT;
use crate::emit::{LOOP_REPORT_ENTRIES, by_hash, loop_limit, loop_report, loop_report_slot};
use crate::native::HwStage;
use crate::structure::{Bool, LaneExit, Structured};

use super::LowerCtx;
use super::builder::SpvBuilder;
use super::types::{
    BIND_STORAGE_BUFFER, BlockId, SpvId, TypeKey, cap, op, storage,
};

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(super) struct LoopInfo {
    pub header: usize,
    pub latches: Vec<usize>,
    pub body: HashSet<usize>,
    pub merge_ir: Option<usize>,
    pub merge_block: BlockId,
    pub latch_block: BlockId,
    pub guard: Option<LoopGuard>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct LoopGuard {
    pub abort_block: BlockId,
    pub counter_var: SpvId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct EdgeStep {
    pub target: BlockId,
    pub set_var: Option<(SpvId, u32)>,
    pub reset_loop_counter: Option<SpvId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SelectionPlan {
    pub merge_block: BlockId,
    pub true_edge: EdgeStep,
    pub false_edge: EdgeStep,
    pub both_loop_escape: bool,
}

#[derive(Debug, Clone)]
pub(super) struct DispatchPlan {
    pub state_var: SpvId,
    pub dispatch_hdr: BlockId,
    pub dispatch_switch: BlockId,
    pub switch_merge: BlockId,
    pub dispatch_cont: BlockId,
    pub dispatch_merge: BlockId,
    pub loop_counters: HashMap<usize, (SpvId, BlockId)>,
    pub global_counter: Option<(SpvId, BlockId)>,
    pub counted_scale: u32,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct DispatchEdge {
    pub edge_block: BlockId,
    pub from_ir: usize,
    pub to_ir: usize,
    pub next_block: BlockId,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(super) struct CfgPlan {
    pub rpo_order: Vec<usize>,
    pub rpo_pos: Vec<usize>,
    pub idom: Vec<Option<usize>>,
    pub ipdom: Vec<Option<usize>>,
    pub loops: HashMap<usize, LoopInfo>,
    pub innermost_loop: Vec<Option<usize>>,
    pub selection_merges: HashMap<usize, SelectionPlan>,
    pub jump_edges: HashMap<usize, EdgeStep>,
    pub demoted_phi_blocks: HashSet<usize>,
    pub block_map: Vec<Option<BlockId>>,
    pub dispatch: Option<DispatchPlan>,
}

#[derive(Default, Clone)]
struct RegionEnv {
    loop_routes: HashMap<usize, EdgeStep>,
    cur_merge: Option<BlockId>,
    sel_routes: HashMap<usize, EdgeStep>,
    sel_var: Option<SpvId>,
}

struct Structurizer<'a> {
    exits: &'a [LaneExit],
    b: &'a mut SpvBuilder,
    rpo_order: &'a [usize],
    rpo_pos: &'a [usize],
    succs: &'a [Vec<usize>],
    idom: &'a [Option<usize>],
    innermost_loop: &'a [Option<usize>],
    parent_loop: &'a HashMap<usize, Option<usize>>,
    loop_exits: &'a HashMap<usize, Vec<usize>>,
    block_map: &'a [Option<BlockId>],
    loops: HashMap<usize, LoopInfo>,
    selection_merges: HashMap<usize, SelectionPlan>,
    jump_edges: HashMap<usize, EdgeStep>,
    used_merges: HashSet<BlockId>,
    demoted_phi_blocks: HashSet<usize>,
    route_var: Option<SpvId>,
}

mod plan;
mod region;
#[cfg(test)]
mod region_tests;
mod exit;
mod graph;
use self::graph::*;
pub(super) use self::plan::analyze_cfg;
#[cfg(test)]
pub(super) use self::plan::analyze_exits;
pub(super) use self::exit::emit_dispatch_skeleton;
pub(super) use self::exit::emit_loop_header_guard;
pub(super) use self::exit::emit_block_exit;
pub(super) use self::graph::linearize_rpo;

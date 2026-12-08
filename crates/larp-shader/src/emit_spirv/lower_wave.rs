use std::collections::HashSet;

use crate::emit::wave::{Op, Section, Shape};
use crate::emit::{by_hash, lower as dxil_lower, sites};
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::ir::{EXEC, Inst, Reg, Value};
use crate::native::{HwStage, StageIo};
use crate::structure::{Atom, Bool, LaneExit, Structured};

use super::LowerCtx;
use super::types::{
    BlockId, SVal, ScalarTy, SpvId, builtin, cap, glsl_op, group_op, op, scope, storage,
};

const EXCHANGE_BATCH_MAX: u32 = 16;
const MAX_LDS_DWORDS: u32 = 8192;

#[derive(Clone, Default)]
pub(crate) struct SplitFacts {
    pub(crate) uniform: HashSet<Value>,
    pub(crate) own_alike: HashSet<Value>,
    pub(crate) own_totals: HashSet<Value>,
    pub(crate) made_of: dxil_lower::Made,
    pub(crate) lds_left: dxil_lower::LdsLeft,
}

#[derive(Clone)]
#[allow(dead_code)]
pub(super) struct WavePlan {
    pub wave64: bool,
    pub split_wave64: bool,
    pub split_lds: bool,
    pub lds_meet: Option<(Vec<bool>, Vec<dxil_lower::Meetings>)>,
    pub flat_group: bool,
    pub host_threads: [u32; 3],
    pub required_subgroup_size: Option<u32>,
    pub lds_exchange_bytes: u32,
    pub exchange_pairs: u32,
    pub all_lanes: Vec<bool>,
    pub split_facts: SplitFacts,
    pub local: bool,
}
mod plan;
mod cross_lane;
mod sections;
mod shape;
use self::shape::*;
mod lane_ops;
use self::lane_ops::*;
mod helpers;
use self::helpers::*;
#[cfg(test)]
mod tests;

pub(super) use self::plan::plan_wave;
pub(super) use self::cross_lane::{lower_cross_lane, lower_dpp};
pub(super) use self::sections::{section_independent_of, lower_wave_sections, exchange_halves_batch, exchange_halves, lower_wide_branch_cond, lower_quad_live};
pub(super) use self::helpers::{console_lane_in, is_split_exchange, all_lanes};

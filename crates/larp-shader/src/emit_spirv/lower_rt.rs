use crate::bvh;
use crate::emit::sites::{
    self, Commit, Kind, Meaning, RTAS_VIEWS, SAMPLE_DWORDS, SAMPLE_SITES, SAMPLES_AT, SAMPLES_KEPT,
    SITE_SAMPLES, SLOT_RT_COUNTS, SLOT_RTAS, SPARES, Synthetic, Tmin, USER_RTAS,
};
use crate::emit::{
    BYTES_IN_HEAP, MEMORY_FAULTS, MEMORY_PAGES, SLOT_FAULTS, SLOT_MEMORY, SLOT_SHIFTS, SLOT_TABLES,
    USER_MEMORY_BASE, heap_view_slot, view_heap_limit, view_title_limit,
};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Reg};
use crate::native::{HwStage, RootType};
use crate::resource::{BvhNodes, Source};

use super::LowerCtx;
use super::types::{
    BIND_STORAGE_BUFFER, BIND_TLAS, GLOBAL_OFF_FAULTS, GLOBAL_OFF_MEMORY, GLOBAL_OFF_RT_COUNTS,
    GLOBAL_OFF_SHIFTS, GLOBAL_OFF_TABLES, PC_OFF_PS_ROOT_BDA, PC_OFF_STAGE0_ROOT_BDA,
    RAW_OFFSET_CLAMP, ROOT_OFF_RTAS_SLOTS, SVal, ScalarTy, SpvId, TypeKey, cap, dec, glsl_op,
    mem_op, mem_sem, op, scope, storage,
};

pub(super) struct OpenQuery {
    pub rq_var: SpvId,
    pub traced_var: SpvId,
    pub ray_vars: [SpvId; 8],
}

struct SiteRay {
    tlas: SpvId,
    tmax: SpvId,
    origin: [SpvId; 3],
    direction: [SpvId; 3],
    tmin: SpvId,
    ray: [SpvId; 8],
}

struct Traced {
    hit: SpvId,
    t: Option<SpvId>,
}

#[derive(Clone, Copy)]
enum NodeAt {
    Buffer {
        slot: SpvId,
        byte: SpvId,
    },
    Memory {
        slot: SpvId,
        byte: SpvId,
        addr64: SpvId,
    },
}

struct BvhRay {
    extent: SpvId,
    origin: [SpvId; 3],
    direction: [SpvId; 3],
    inverse: [SpvId; 3],
}

mod ray_site;
use self::ray_site::*;
mod query_ops;
use self::query_ops::*;
mod trace_ops;
use self::trace_ops::*;
mod committed_ops;
mod bvh_walk;
pub(super) use self::ray_site::ray_valid;
pub(super) use self::committed_ops::lower_synthetic_rt;
pub(super) use self::bvh_walk::lower_bvh_intersect;

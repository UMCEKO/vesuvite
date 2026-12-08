use std::collections::HashSet;

use crate::emit::{
    EVERY_ENTRY, MEMORY_FAULTS, MEMORY_PAGES, SLOT_FAULTS, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES,
    SLOT_STRIDES_COUNT, SLOT_TABLES, USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
    heap_view_slot, view_heap_limit, view_title_limit,
};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Reg, Value, operand_reads};
use crate::native::{HwStage, ResourceType, RootType, UsedResource};
use crate::resource::{Address, CODE, MEMORY, Role, Site, Source};

use super::types::{
    BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE,
    BIND_STORAGE_TEXEL, BIND_UNIFORM_TEXEL, GLOBAL_OFF_FAULTS, GLOBAL_OFF_MEMORY,
    GLOBAL_OFF_SHIFTS, GLOBAL_OFF_STRIDES, GLOBAL_OFF_TABLES, ImageKey, RAW_OFFSET_CLAMP,
    SAMPLER_HEAP_CLAMP, SVal, ScalarTy, SpvId, TYPED_ELEM_CLAMP, TypeKey, cap, dec, dim, exec_mode,
    glsl_op, img_fmt, img_op, mem_sem, op, scope, storage,
};
use super::{LowerCtx, RootDescKind};

type Why = &'static str;

const STORAGE_IMAGE_CLASS: u32 = 11;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Numeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

#[derive(Debug, Clone, Copy)]
enum RawTarget {
    Bda { addr: SpvId, size: SpvId, read_only: bool },
    Set0 { slot: SpvId, non_uniform: bool },
}

#[derive(Debug, Clone, Copy)]
enum PreparedRawRead {
    Bda { addr: SpvId, size: SpvId, read_only: bool },
    Set0 { buf_ptr: SpvId, non_uniform: bool },
}

#[derive(Debug, Clone, Copy)]
enum AtomicKind {
    Add,
    Sub,
    And,
    Or,
    Xor,
    SMin,
    SMax,
    UMin,
    UMax,
    Swap,
    CmpSwap,
}

#[derive(Clone, Copy)]
enum TypeVote {
    Strong(ScalarTy),
    WeakF32,
}

#[derive(Default, Clone, Copy)]
struct ScalarVotes {
    f32: bool,
    u32: bool,
    i32: bool,
    weak_f32: bool,
}

mod entry;
mod flat_lds;
use self::flat_lds::*;
mod raw_set0;
use self::raw_set0::*;
mod descriptor;
use self::descriptor::*;
mod memory;
use self::memory::*;
mod buffer;
use self::buffer::*;
mod image;
use self::image::*;
mod image_sample;
use self::image_sample::*;
mod vote_uses;
use self::vote_uses::*;
mod vote_defs;
use self::vote_defs::*;
mod vote_index;
pub(super) use self::vote_index::VoteMemo;
pub(super) use self::entry::lower_smem;
pub(super) use self::entry::lower_buffer;
pub(super) use self::entry::lower_image;
pub(super) use self::flat_lds::lower_flat_memory;
pub(super) use self::flat_lds::lower_lds;

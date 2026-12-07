use std::collections::{HashMap, HashSet};

use crate::ShaderError;
use crate::emit::USER_GROUP_BASE;
use crate::emit::container::SigElement;
use crate::gfx10::{Fields, Operand};
use crate::io::{Barycentric, Export, Input, Interp, Target};
use crate::ir::{Inst, Reg};
use crate::native::{HwStage, RootType, StageIo};
use crate::resource::Site;

use super::builder::{SpvBuilder, encode_str};
use super::types::{
    SPIRV_MAGIC, SVal, ScalarTy, SpvId, TypeKey, builtin, cap, dec, exec_mode, exec_model, glsl_op,
    op, storage,
};
use super::{IoSemantic, LowerCtx};

const RECT_VERTICES: u32 = 6;
const RECT_MAX_SCALARS: u32 = 1024;
const CAP_MULTI_VIEWPORT: u32 = 57;

#[derive(Clone, Copy)]
enum InterpEval {
    Mode(u8),
    Weights {
        p0: bool,
        i: Option<SpvId>,
        j: Option<SpvId>,
    },
}

type PackedLayout = Vec<(u8, Vec<(u8, u8, u8, u8)>)>;
mod decl;
mod export;
mod input;
mod link;
mod load;
mod output;
mod rect_list;
mod signature;
use self::link::*;
use self::load::*;
use self::output::*;
use self::signature::*;
pub use self::link::link_stage_io;
pub use self::rect_list::{rect_list_gs_for_spirv, rect_list_gs_spirv};
pub(super) use self::decl::declare_stage_io;
pub(super) use self::export::{emit_quad_mask_kill, lower_export};
pub(super) use self::input::{lower_input, lower_interp};
pub(super) use self::output::{half_outputs, packed_half};

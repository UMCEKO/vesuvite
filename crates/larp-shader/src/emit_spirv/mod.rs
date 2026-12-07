pub mod builder;
mod lower_alu;
mod lower_cfg;
mod lower_io;
mod lower_mem;
mod lower_mesh;
mod lower_rt;
mod lower_wave;
mod opt;
pub mod types;
pub mod validate;

pub use self::lower_io::{link_stage_io, rect_list_gs_for_spirv, rect_list_gs_spirv};
pub use self::validate::{remap_dxc_spirv, validate_spirv};

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::ShaderError;
use crate::dxbc::{Container, FourCC};
use crate::emit::container::SigElement;
use crate::emit::{StaticSampler, UserData, by_hash, sites, wave};
use crate::gfx10::Fields;
use crate::io::{Export, Input, Interp, Io};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, RootType, StageIo};
use crate::resource::{Address, Resources, Role, Site, Source};
use crate::structure::{Atom, Bool, Reordered, Structured};

use self::builder::SpvBuilder;
pub use self::types::{
    BDA_BUFFER_SIZE, BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER,
    BIND_STORAGE_IMAGE, BIND_STORAGE_TEXEL, BIND_TLAS, BIND_UNIFORM_TEXEL, BdaBuffer, BlockId,
    GLOBAL_BUFFERS_SIZE, GLOBAL_OFF_FAULTS, GLOBAL_OFF_MEMORY, GLOBAL_OFF_POOL,
    GLOBAL_OFF_RT_COUNTS, GLOBAL_OFF_SHIFTS, GLOBAL_OFF_SINK_VA, GLOBAL_OFF_STRIDES,
    GLOBAL_OFF_TABLES, GLOBAL_OFF_ZERO_VA, GlobalBuffers,
    INLINE_USER_DATA_CS, INLINE_USER_DATA_GFX, ImageKey, PC_OFF_CS_UD, PC_OFF_GLOBALS_BDA,
    PC_OFF_PS_ROOT_BDA, PC_OFF_PS_UD, PC_OFF_STAGE0_ROOT_BDA, PC_OFF_STAGE0_UD,
    PUSH_CONSTANTS_SIZE, PushConstantsCompute, PushConstantsGraphics, RAW_OFFSET_CLAMP,
    ROOT_OFF_DESCS, ROOT_OFF_INSTANCES, ROOT_OFF_RTAS_SLOTS, ROOT_OFF_USER_DATA,
    SAMPLER_HEAP_CLAMP, SET_BINDLESS, SET_SAMPLERS_PS, SET_SAMPLERS_STAGE0, SVal, ScalarTy,
    SpirvCapabilities, SpvId, StageRootTableHeader, TYPED_ELEM_CLAMP, TypeKey,
};
use self::types::{builtin, cap, dec, exec_mode, exec_model, mem_op, mem_sem, op, scope, storage};

const GS_ALLOC_REQ: u16 = 9;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RootDescKind {
    Cbv = 0,
    Srv = 1,
    Uav = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RootBinding {
    pub kind: RootDescKind,
    pub slot: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpirvMeshInfo {
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub topology: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoSemantic {
    pub name: String,
    pub index: u32,
    pub kind: u8,
    pub comp: u8,
    pub row: u32,
    pub col: u8,
    pub cols: u8,
    pub location: u32,
    pub component: u8,
    pub per_primitive: bool,
    pub var_id: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpirvOptions {
    pub quad_mask: bool,
    pub subgroup_uniform_cf: bool,
    pub maximal_reconvergence: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpirvShader {
    pub stage: HwStage,
    pub spirv: Vec<u32>,
    pub entry_point: &'static str,
    pub workgroup_size: Option<[u32; 3]>,
    pub required_subgroup_size: Option<u32>,
    pub mesh_info: Option<SpirvMeshInfo>,
    pub uses_bda_user_data: bool,
    pub uses_globals_table: bool,
    pub rtas_mask: u8,
    pub rt_instances_mask: u8,
    pub capabilities: SpirvCapabilities,
    pub user_data: Vec<UserData>,
    pub samplers: Vec<[u32; 4]>,
    pub static_samplers: Vec<StaticSampler>,
    pub root_bindings: Vec<RootBinding>,
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
    pub root_uavs: Vec<u8>,
    pub root_indexed_views: Vec<crate::resource::RootIndexedView>,
    pub half_views: Vec<(u8, u32)>,
    pub half_accesses: u32,
    pub lds_meetings: [u32; 2],
    pub constant_reads: Vec<(u8, u32, u32, u32)>,
    pub slot_views: Vec<(u8, u32)>,
    pub input_semantics: Vec<IoSemantic>,
    pub output_semantics: Vec<IoSemantic>,
    pub prim_output_semantics: Vec<IoSemantic>,
}

impl SpirvShader {
    pub fn to_host_shader(&self) -> crate::emit::HostShader {
        crate::emit::HostShader {
            stage: self.stage,
            dxil: Vec::new(),
            user_data: self.user_data.clone(),
            samplers: self.samplers.clone(),
            static_samplers: self.static_samplers.clone(),
            root_cbvs: self.root_cbvs.clone(),
            root_srvs: self.root_srvs.clone(),
            root_uavs: self.root_uavs.clone(),
            root_indexed_views: self.root_indexed_views.clone(),
            half_views: self.half_views.clone(),
            half_accesses: self.half_accesses,
            lds_meetings: self.lds_meetings,
            constant_reads: self.constant_reads.clone(),
            slot_views: self.slot_views.clone(),
        }
    }

    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }

    pub fn uses_root_table(&self) -> bool {
        self.uses_bda_user_data
            || self.rtas_mask != 0
            || self.rt_instances_mask != 0
            || !self.root_bindings.is_empty()
    }

    pub fn spirv_bytes(&self) -> &[u8] {
        let len = self.spirv.len() * 4;
        unsafe { std::slice::from_raw_parts(self.spirv.as_ptr().cast::<u8>(), len) }
    }
}

pub fn spirv_sources() -> &'static [&'static str] {
    &[
        include_str!("analysis.rs"),
        include_str!("builder.rs"),
        include_str!("builder/bda.rs"),
        include_str!("builder/bda_vec.rs"),
        include_str!("builder/block_ops.rs"),
        include_str!("builder/constants.rs"),
        include_str!("builder/demote.rs"),
        include_str!("builder/finish.rs"),
        include_str!("builder/inst.rs"),
        include_str!("builder/ops.rs"),
        include_str!("builder/setup.rs"),
        include_str!("builder/type_keys.rs"),
        include_str!("ctx_bda.rs"),
        include_str!("ctx_eval.rs"),
        include_str!("ctx_value.rs"),
        include_str!("instruction.rs"),
        include_str!("lower_alu.rs"),
        include_str!("lower_alu/compare.rs"),
        include_str!("lower_alu/conv.rs"),
        include_str!("lower_alu/cvt_pack.rs"),
        include_str!("lower_alu/div.rs"),
        include_str!("lower_alu/floats.rs"),
        include_str!("lower_alu/operands.rs"),
        include_str!("lower_alu/perm_sad.rs"),
        include_str!("lower_alu/prims.rs"),
        include_str!("lower_alu/salu.rs"),
        include_str!("lower_alu/valu.rs"),
        include_str!("lower_alu/valu_f64.rs"),
        include_str!("lower_alu/valu_int.rs"),
        include_str!("lower_alu/writeback.rs"),
        include_str!("lower_cfg.rs"),
        include_str!("lower_cfg/exit.rs"),
        include_str!("lower_cfg/graph.rs"),
        include_str!("lower_cfg/plan.rs"),
        include_str!("lower_cfg/region.rs"),
        include_str!("lower_io.rs"),
        include_str!("lower_io/decl.rs"),
        include_str!("lower_io/export.rs"),
        include_str!("lower_io/input.rs"),
        include_str!("lower_io/link.rs"),
        include_str!("lower_io/load.rs"),
        include_str!("lower_io/output.rs"),
        include_str!("lower_io/rect_list.rs"),
        include_str!("lower_io/signature.rs"),
        include_str!("lower_mem.rs"),
        include_str!("lower_mem/buffer.rs"),
        include_str!("lower_mem/descriptor.rs"),
        include_str!("lower_mem/entry.rs"),
        include_str!("lower_mem/flat_lds.rs"),
        include_str!("lower_mem/image.rs"),
        include_str!("lower_mem/image_sample.rs"),
        include_str!("lower_mem/memory.rs"),
        include_str!("lower_mem/raw_set0.rs"),
        include_str!("lower_mem/vote_defs.rs"),
        include_str!("lower_mem/vote_uses.rs"),
        include_str!("lower_mesh.rs"),
        include_str!("lower_rt.rs"),
        include_str!("lower_rt/bvh_walk.rs"),
        include_str!("lower_rt/committed_ops.rs"),
        include_str!("lower_rt/query_ops.rs"),
        include_str!("lower_rt/ray_site.rs"),
        include_str!("lower_rt/trace_ops.rs"),
        include_str!("lower_wave.rs"),
        include_str!("lower_wave/cross_lane.rs"),
        include_str!("lower_wave/helpers.rs"),
        include_str!("lower_wave/lane_ops.rs"),
        include_str!("lower_wave/plan.rs"),
        include_str!("lower_wave/sections.rs"),
        include_str!("lower_wave/shape.rs"),
        include_str!("lower_wave/tests.rs"),
        include_str!("mod.rs"),
        include_str!("opt.rs"),
        include_str!("opt/dom_gvn.rs"),
        include_str!("opt/domtree.rs"),
        include_str!("opt/helpers.rs"),
        include_str!("opt/licm.rs"),
        include_str!("opt/pipeline.rs"),
        include_str!("opt/simplify.rs"),
        include_str!("opt/ssa.rs"),
        include_str!("opt/tests.rs"),
        include_str!("opt/tests/cfg_mem.rs"),
        include_str!("opt/tests/folding.rs"),
        include_str!("opt/tests/licm_bda.rs"),
        include_str!("opt/tests/sweep.rs"),
        include_str!("phis.rs"),
        include_str!("program.rs"),
        include_str!("quad_mask.rs"),
        include_str!("retry.rs"),
        include_str!("tests.rs"),
        include_str!("tests/basics.rs"),
        include_str!("tests/images.rs"),
        include_str!("tests/sweeps.rs"),
        include_str!("tests/wave_barriers.rs"),
        include_str!("translate.rs"),
        include_str!("types.rs"),
        include_str!("validate.rs"),
        include_str!("validate/check.rs"),
        include_str!("validate/opcodes.rs"),
        include_str!("validate/remap.rs"),
        include_str!("validate/remap_module.rs"),
        include_str!("validate/tests.rs"),
        include_str!("validate/util.rs"),
    ]
}

#[allow(dead_code)]
pub(super) struct LowerCtx<'a> {
    pub b: SpvBuilder,
    pub entry: BlockId,
    pub cur: BlockId,
    pub native: &'a NativeProgram,
    pub p: &'a Program,
    pub st: &'a Structured,
    pub io: &'a Io,
    pub res: &'a Resources,
    pub opts: SpirvOptions,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    pub prims: Vec<SigElement>,
    pub mesh_stride: u32,
    pub rules: by_hash::Rules,
    pub block_map: Vec<Option<BlockId>>,
    pub tail_map: Vec<Option<BlockId>>,
    pub vals: HashMap<Value, SVal>,
    pub floats: HashMap<Value, SpvId>,
    pub bools: HashMap<(BlockId, bool, Bool), SpvId>,
    pub reordered: Reordered,
    pub lane_bits: HashMap<Value, SpvId>,
    pub mask_phis: HashMap<Value, SpvId>,
    pub ballots: HashMap<Value, (SpvId, SpvId)>,
    pub balloting: HashSet<Value>,
    pub def_block: HashMap<Value, usize>,
    pub cur_ir: usize,
    pub cur_inst: usize,
    pub src0: Option<SpvId>,
    pub dpp_guard: Option<SpvId>,
    pub unguarded: bool,
    pub mode16: Option<u8>,
    pub round16: Vec<Option<u8>>,
    pub abort: Option<BlockId>,
    pub exported: Vec<bool>,
    pub descriptors: HashMap<(Site, bool), &'a Source>,
    pub scalar: HashMap<Site, Address>,
    pub exports: HashMap<Site, &'a Export>,
    pub interps: HashMap<Site, &'a Interp>,
    pub sections: HashMap<usize, HashMap<usize, wave::Section>>,
    pub section_out: HashSet<Value>,
    pub pc_var: Option<SpvId>,
    pub globals_bda: Option<SpvId>,
    pub root_bda: Option<SpvId>,
    pub zero_va: Option<SpvId>,
    pub sink_va: Option<SpvId>,
    pub bda_desc_cache: HashMap<(u8, u32), (SpvId, SpvId)>,
    pub uses_bda_user_data: bool,
    pub uses_globals_table: bool,
    pub user_first: u32,
    pub user_reads: BTreeMap<u32, UserData>,
    pub samplers: Vec<[u32; 4]>,
    pub cmp_samplers: u64,
    pub root_bindings: Vec<RootBinding>,
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
    pub root_uavs: Vec<u8>,
    pub rtas_mask: u8,
    pub rt_instances_mask: u8,
    pub ordered_views: bool,
    pub writes_uavs: bool,
    pub device_barrier: bool,
    pub half_views: BTreeSet<(u8, u32)>,
    pub half_accesses: u32,
    pub constant_reads: BTreeMap<(u8, u32), (u32, u32)>,
    pub slot_entries: BTreeSet<(u8, u32)>,
    pub set0_vars: HashMap<(u32, SpvId, bool), SpvId>,
    pub static_sampler_vars: HashMap<u32, SpvId>,
    pub lds_dwords: u32,
    pub lds_var_id: Option<SpvId>,
    pub threads: Option<[u32; 3]>,
    pub wave_size: Option<u32>,
    pub console_lanes: bool,
    pub split_lds: bool,
    pub lds_meet: Option<(Vec<bool>, Vec<crate::emit::lower::Meetings>)>,
    pub split_facts: lower_wave::SplitFacts,
    pub made: HashMap<Value, SpvId>,
    pub made_read_vals: HashSet<Value>,
    pub lds_meetings: [u32; 2],
    pub exchange: Option<(u32, bool, Vec<bool>)>,
    pub exchange_pairs: u32,
    pub lane_batch: HashMap<(usize, usize), SpvId>,
    pub mask_scc: HashMap<Value, Bool>,
    pub scc_evaling: HashSet<Value>,
    pub read_vals: HashSet<Value>,
    pub in_guard: u32,
    pub pre_guard_block: Option<BlockId>,
    pub clane: Option<SpvId>,
    pub pair: Option<SpvId>,
    pub no_barrier: HashSet<usize>,
    pub flat_tid: Option<SpvId>,
    pub input_semantics: Vec<IoSemantic>,
    pub output_semantics: Vec<IoSemantic>,
    pub prim_output_semantics: Vec<IoSemantic>,
    pub builtin_vars: HashMap<(u32, u32), SpvId>,
    pub io_input_vars: HashMap<usize, SpvId>,
    pub io_output_vars: HashMap<usize, SpvId>,
    pub io_prim_vars: HashMap<usize, SpvId>,
    pub mesh_info: Option<SpirvMeshInfo>,
    pub depth_mode: Option<u32>,
    pub early_depth: bool,
    pub open_queries: HashMap<u32, (SpvId, SpvId, [SpvId; 8])>,
    pub code_table: Option<(SpvId, u32, u32)>,
}

#[cfg(test)]
mod tests;
mod analysis;
mod ctx_bda;
mod ctx_eval;
mod ctx_value;
mod instruction;
mod phis;
mod program;
mod quad_mask;
mod retry;
mod translate;
use self::analysis::*;
use self::instruction::*;
use self::phis::*;
use self::program::*;
use self::retry::*;
#[cfg(test)]
use self::translate::translate_spirv_built;
pub use self::quad_mask::quad_mask_ps_spirv;
pub use self::translate::{translate_spirv, translate_spirv_quad_masked, translate_spirv_with_options};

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

pub fn translate_spirv(container: &[u8]) -> Result<SpirvShader, ShaderError> {
    translate_spirv_with_options(container, &SpirvOptions::default())
}

pub fn translate_spirv_quad_masked(container: &[u8]) -> Result<SpirvShader, ShaderError> {
    let opts = SpirvOptions {
        quad_mask: true,
        ..SpirvOptions::default()
    };
    translate_spirv_with_options(container, &opts)
}

pub fn translate_spirv_with_options(
    container: &[u8],
    opts: &SpirvOptions,
) -> Result<SpirvShader, ShaderError> {
    let c = Container::parse(container)?;
    let native = crate::emit::translated_program(&c)?;
    let p = crate::spill::build(&native)?;
    if let Some(q) = sites::substituted(&c, &native, &p)
        && let Ok(shader) = translate_spirv_built(&c, &native, &q, opts)
    {
        return Ok(shader);
    }
    translate_spirv_built(&c, &native, &p, opts)
}

fn translate_spirv_built(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    opts: &SpirvOptions,
) -> Result<SpirvShader, ShaderError> {
    if native.stage != HwStage::Ps {
        return crate::structure::without_live_quads(|| {
            translate_spirv_structured(c, native, p, opts)
        });
    }
    match translate_spirv_structured(c, native, p, opts) {
        Err(_) if !crate::structure::live_quad_sources(p).is_empty() => {
            crate::structure::without_live_quads(|| translate_spirv_structured(c, native, p, opts))
        }
        r => r,
    }
}

fn translate_spirv_structured(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    opts: &SpirvOptions,
) -> Result<SpirvShader, ShaderError> {
    let st = crate::structure::structure(p);
    let res = crate::resource::track(p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = crate::io::raise(p, native)?;
    let st = st?;
    crate::ir::with_gone(by_hash::stripped_gone(c), || {
        let _rules = by_hash::enter(by_hash::rules(c));
        let _hash = by_hash::enter_hash(by_hash::hash(c));
        let _lowering = by_hash::enter_lowering(by_hash::lowering(c));
        emit_spirv_with_retries(c, native, p, &st, &io, &res, opts)
    })
}

fn emit_spirv_with_retries(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    st: &Structured,
    io: &Io,
    res: &Resources,
    opts: &SpirvOptions,
) -> Result<SpirvShader, ShaderError> {
    use crate::emit::lower as dxil_lower;
    let original = emit_spirv_program(c, native, p, st, io, res, opts);
    let stuck = match &original {
        Ok(s) => s.required_subgroup_size == Some(64),
        Err(ShaderError::Unsupported { what, .. }) => dxil_lower::needs_every_lane(what),
        Err(_) => false,
    };
    let exact_only = matches!(&original, Err(ShaderError::Unsupported { what, .. }) if *what == dxil_lower::MASK_ELSEWHERE);
    if stuck && native.stage == HwStage::Cs && native.wave64 && crate::emit::host_uses_wave32() {
        let done = |r: &Result<SpirvShader, ShaderError>| {
            matches!(r, Ok(s) if s.required_subgroup_size != Some(64))
        };
        let idiom = |p: &Program, st: &Structured| dxil_lower::wave_local(p, st).is_ok();
        let form = |p: Option<Program>| {
            p.and_then(|p| {
                let st = crate::structure::structure(&p).ok()?;
                let io = crate::io::raise(&p, native).ok()?;
                let res =
                    crate::resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
                Some((p, st, io, res))
            })
        };
        if matches!(
            by_hash::rule(c),
            Some(by_hash::Rule::WaveWide | by_hash::Rule::WaveWideMade)
        ) {
            let again = widen_spirv(c, native, p, false, opts);
            if done(&again) {
                return again;
            }
        }
        let forms = [
            form(crate::ir::without_early_outs(p)),
            form(crate::ir::without_skips(p, false)),
        ];
        for f in &forms {
            if let Some((fp, fst, fio, fres)) = f {
                let again = emit_spirv_program(c, native, fp, fst, fio, fres, opts);
                if done(&again) {
                    return again;
                }
            }
        }
        let deep = form(crate::ir::without_skips(p, true));
        for exact in [true, false] {
            if !exact {
                if let Some((fp, fst, fio, fres)) = &deep {
                    let again = emit_spirv_program(c, native, fp, fst, fio, fres, opts);
                    if done(&again) {
                        return again;
                    }
                }
                if by_hash::rule(c) == Some(by_hash::Rule::ConsoleBranches) {
                    let again = widen_spirv(c, native, p, true, opts);
                    if done(&again) {
                        return again;
                    }
                }
            }
            if exact_only {
                continue;
            }
            if idiom(p, st) == exact {
                let local = dxil_lower::with_local_waves(|| {
                    emit_spirv_program(c, native, p, st, io, res, opts)
                });
                if done(&local) {
                    return local;
                }
            }
            for f in &forms {
                if let Some((fp, fst, fio, fres)) = f
                    && idiom(fp, fst) == exact
                {
                    let local = dxil_lower::with_local_waves(|| {
                        emit_spirv_program(c, native, fp, fst, fio, fres, opts)
                    });
                    if done(&local) {
                        return local;
                    }
                }
            }
        }
        if !exact_only {
            for f in &forms {
                if let Some((fp, fst, fio, fres)) = f {
                    let local = dxil_lower::with_local_waves_any(|| {
                        emit_spirv_program(c, native, fp, fst, fio, fres, opts)
                    });
                    if done(&local) {
                        return local;
                    }
                }
            }
            let local = dxil_lower::with_local_waves_any(|| {
                emit_spirv_program(c, native, p, st, io, res, opts)
            });
            if done(&local) {
                return local;
            }
        }
        let bases = [
            deep.as_ref().map(|f| &f.0),
            forms[1].as_ref().map(|f| &f.0),
            forms[0].as_ref().map(|f| &f.0),
            Some(p),
        ];
        if let Some(base) = bases.into_iter().flatten().next() {
            let again = widen_spirv(c, native, base, false, opts);
            if done(&again) {
                return again;
            }
        }
    }
    original
}

fn widen_spirv(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    per_lane_resources: bool,
    opts: &SpirvOptions,
) -> Result<SpirvShader, ShaderError> {
    use crate::emit::lower as dxil_lower;
    const NOT: ShaderError = ShaderError::Unsupported {
        offset: 0,
        what: "widen",
    };
    match native.io {
        StageIo::Cs(_) if !(native.wave64 && crate::emit::host_uses_wave32()) => {}
        StageIo::Cs(cs) if cs.threads.iter().product::<u32>() == 64 => {}
        _ => return Err(NOT),
    }
    let mut wide = HashSet::new();
    let per_lane = if per_lane_resources {
        let st = crate::structure::structure(p)?;
        Some(crate::resource::track(p, &native.layout, native.stage, Some(&st))?)
    } else {
        None
    };
    loop {
        let st = crate::structure::structure_wide(p, &wide)?;
        let io = crate::io::raise(p, native)?;
        let tracked;
        let res = match &per_lane {
            Some(res) => res,
            None => {
                tracked = crate::resource::track(p, &native.layout, native.stage, Some(&st))?;
                &tracked
            }
        };
        dxil_lower::take_needs();
        let r = emit_spirv_program(c, native, p, &st, &io, res, opts);
        let needs = dxil_lower::take_needs();
        let stuck = matches!(&r, Err(ShaderError::Unsupported { what, .. }) if dxil_lower::needs_every_lane(what))
            || matches!(&r, Ok(s) if s.required_subgroup_size == Some(64)) && !needs.is_empty();
        if !stuck {
            return r;
        }
        let more: Vec<usize> = dxil_lower::branches_around_of(p, &st, res, &needs)
            .unwrap_or_default()
            .into_iter()
            .filter(|b| !wide.contains(b))
            .collect();
        if more.is_empty() {
            return r;
        }
        wide.extend(more);
    }
}

fn emit_spirv_program(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    st: &Structured,
    io: &Io,
    res: &Resources,
    opts: &SpirvOptions,
) -> Result<SpirvShader, ShaderError> {
    let sig = |fourcc| -> Result<Vec<SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => crate::emit::signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    let mut outputs = sig(FourCC::OSG1)?;
    let psv_modes = c
        .part(FourCC::PSV0)
        .and_then(|part| crate::emit::psv_interps(part.data, pixel));
    let interpolated = if pixel { &mut inputs } else { &mut outputs };
    for e in interpolated {
        let from_psv = psv_modes.as_ref().and_then(|m| {
            let key = match e.row {
                Some(r) => (true, r, e.col, 0),
                None => (false, 0, 0, e.kind),
            };
            m.get(&key).copied().filter(|&mode| mode != 0)
        });
        e.interp = from_psv.unwrap_or(match (e.kind, e.comp) {
            (3, _) => 4,
            (13, _) => 1,
            (28, _) => 2,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        });
    }
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            if !matches!(e.interp, 5 | 7) {
                e.interp = 5;
            }
        }
    }
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| e.kind != 30);
    for e in &mut prims {
        e.interp = 1;
    }
    let mesh_stride = match &native.io {
        StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|part| part.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };

    let rules = by_hash::rules(c);
    let mut ctx = LowerCtx::new(
        native,
        p,
        st,
        io,
        res,
        inputs,
        outputs,
        prims,
        mesh_stride,
        *opts,
        rules,
    );

    let wave_plan = lower_wave::plan_wave(&ctx);
    ctx.wave_size = wave_plan.required_subgroup_size;
    ctx.console_lanes = wave_plan.required_subgroup_size.is_some();
    ctx.split_lds = wave_plan.split_lds;
    ctx.lds_meet = wave_plan.lds_meet;
    ctx.split_facts = wave_plan.split_facts;
    if wave_plan.split_wave64 && wave_plan.lds_exchange_bytes > 0 {
        let slot = ctx.lds_dwords;
        ctx.lds_dwords += wave_plan.lds_exchange_bytes.div_ceil(4);
        let small = wave_plan.host_threads.iter().product::<u32>() <= 32;
        ctx.exchange = Some((slot, small, wave_plan.all_lanes));
        ctx.exchange_pairs = wave_plan.exchange_pairs.max(1);
    }

    let unsup = |offset, what| ShaderError::Unsupported { offset, what };
    lower_io::declare_stage_io(&mut ctx).map_err(|w| unsup(0, w))?;
    if native.stage == HwStage::Ms {
        lower_mesh::declare_mesh_outputs(&mut ctx).map_err(|w| unsup(0, w))?;
    }

    let cfg = lower_cfg::analyze_cfg(st, &mut ctx.b);
    ctx.block_map = cfg.block_map.clone();

    for b in 0..p.blocks.len() {
        let found = wave::sections(p, b);
        if !found.is_empty() {
            for sec in found.values() {
                for &v in sec.shapes.keys() {
                    ctx.section_out.insert(v);
                }
            }
            ctx.sections.insert(b, found);
        }
    }

    ctx.set_cur(ctx.entry);
    lower_entry_inputs(&mut ctx);
    if native.stage == HwStage::Ms {
        lower_mesh::emit_mesh_entry_alloc(&mut ctx).map_err(|w| unsup(0, w))?;
    }
    if native.stage == HwStage::Ps && opts.quad_mask {
        let mask = ctx.host_word(RootType::Other(crate::emit::USER_QUAD_MASK), 0, 0);
        lower_io::emit_quad_mask_kill(&mut ctx, mask);
    }
    if cfg.dispatch.is_some() {
        lower_cfg::emit_dispatch_skeleton(&mut ctx, &cfg);
    } else if let Some(&first_ir) = cfg.rpo_order.first()
        && let Some(first_spv) = cfg.ir_block(first_ir)
    {
        ctx.b.terminate_branch(ctx.cur, first_spv);
    } else {
        ctx.b.terminate_return(ctx.cur);
    }

    let mut data_phis: Vec<(SpvId, usize, usize, bool)> = Vec::new();
    let mut mask_phi_list: Vec<(SpvId, usize, usize)> = Vec::new();
    let mut made_phi_list: Vec<(SpvId, usize, usize)> = Vec::new();
    let mut sm_data_phis: HashMap<usize, Vec<(SpvId, usize, bool)>> = HashMap::new();
    let mut sm_mask_phis: HashMap<usize, Vec<(SpvId, usize)>> = HashMap::new();
    let mut sm_made_phis: HashMap<usize, Vec<(SpvId, usize)>> = HashMap::new();
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let ptr_bool = ctx.b.ty_ptr(storage::FUNCTION, bool_ty);
    let ptr_u32 = ctx.b.ty_ptr(storage::FUNCTION, u32_ty);
    let c_false = ctx.b.const_bool(false);
    let c_zero = ctx.b.const_u32(0);
    let mut phi_u32_pool: Vec<SpvId> = Vec::new();
    let mut phi_bool_pool: Vec<SpvId> = Vec::new();
    for &ir_b in &cfg.rpo_order {
        let spv_b = cfg.ir_block(ir_b).expect("reachable IR block");
        let use_var = cfg.dispatch.is_some() || cfg.demoted_phi_blocks.contains(&ir_b);
        let mut u32_slot = 0usize;
        let mut bool_slot = 0usize;
        for (pi, phi) in p.blocks[ir_b].phis.iter().enumerate() {
            if st.phi_masks.contains_key(&phi.value) {
                let id = if use_var {
                    let var = if bool_slot < phi_bool_pool.len() {
                        phi_bool_pool[bool_slot]
                    } else {
                        let v = ctx.b.add_local_var(ptr_bool);
                        ctx.b.emit(ctx.entry, op::STORE, &[v, c_false]);
                        phi_bool_pool.push(v);
                        v
                    };
                    bool_slot += 1;
                    sm_mask_phis.entry(ir_b).or_default().push((var, pi));
                    ctx.b.emit_res(spv_b, op::LOAD, bool_ty, &[var])
                } else {
                    let id = ctx.b.emit_phi(spv_b, bool_ty);
                    mask_phi_list.push((id, ir_b, pi));
                    id
                };
                ctx.mask_phis.insert(phi.value, id);
                ctx.lane_bits.insert(phi.value, id);
            }
            if matches!(phi.reg, Reg::S(code) if code == EXEC || code == EXEC + 1) {
                ctx.vals.insert(phi.value, SVal::Missing("a lane mask"));
            } else if phi.reg == Reg::Scc {
                let id = if use_var {
                    let var = if bool_slot < phi_bool_pool.len() {
                        phi_bool_pool[bool_slot]
                    } else {
                        let v = ctx.b.add_local_var(ptr_bool);
                        ctx.b.emit(ctx.entry, op::STORE, &[v, c_false]);
                        phi_bool_pool.push(v);
                        v
                    };
                    bool_slot += 1;
                    sm_data_phis.entry(ir_b).or_default().push((var, pi, true));
                    ctx.b.emit_res(spv_b, op::LOAD, bool_ty, &[var])
                } else {
                    let id = ctx.b.emit_phi(spv_b, bool_ty);
                    data_phis.push((id, ir_b, pi, true));
                    id
                };
                ctx.vals.insert(phi.value, SVal::Bool(id));
            } else {
                let id = if use_var {
                    let var = if u32_slot < phi_u32_pool.len() {
                        phi_u32_pool[u32_slot]
                    } else {
                        let v = ctx.b.add_local_var(ptr_u32);
                        ctx.b.emit(ctx.entry, op::STORE, &[v, c_zero]);
                        phi_u32_pool.push(v);
                        v
                    };
                    u32_slot += 1;
                    sm_data_phis.entry(ir_b).or_default().push((var, pi, false));
                    ctx.b.emit_res(spv_b, op::LOAD, u32_ty, &[var])
                } else {
                    let id = ctx.b.emit_phi(spv_b, u32_ty);
                    data_phis.push((id, ir_b, pi, false));
                    id
                };
                ctx.vals.insert(phi.value, SVal::U32(id));
            }
            if ctx.split_facts.made_of.makes.contains(&phi.value) {
                let id = if use_var {
                    let v = ctx.b.add_local_var(ptr_u32);
                    ctx.b.emit(ctx.entry, op::STORE, &[v, c_zero]);
                    sm_made_phis.entry(ir_b).or_default().push((v, pi));
                    ctx.b.emit_res(spv_b, op::LOAD, u32_ty, &[v])
                } else {
                    let id = ctx.b.emit_phi(spv_b, u32_ty);
                    made_phi_list.push((id, ir_b, pi));
                    id
                };
                ctx.made.insert(phi.value, id);
            }
        }
    }

    let mut sm_edges: Vec<lower_cfg::DispatchEdge> = Vec::new();
    for &ir_b in &cfg.rpo_order {
        let spv_b = cfg.ir_block(ir_b).expect("reachable IR block");
        ctx.set_cur(spv_b);
        ctx.cur_ir = ir_b;
        let preds: Vec<usize> = p.blocks[ir_b]
            .preds
            .iter()
            .copied()
            .filter(|&q| cfg.ir_block(q).is_some())
            .collect();
        ctx.exported[ir_b] = !preds.is_empty()
            && preds
                .iter()
                .all(|&q| ctx.exported[q] || block_has_done_export(&ctx, q));

        lower_cfg::emit_loop_header_guard(&mut ctx, &cfg, ir_b);
        if ctx.lds_meet.as_ref().is_some_and(|(_, m)| m[ir_b].start) {
            let left = ctx
                .split_facts
                .lds_left
                .start
                .get(ir_b)
                .copied()
                .unwrap_or(false);
            ctx.lds_meetings[usize::from(left)] += 1;
            if !left {
                ctx.group_barrier(ctx.cur, false);
            }
        }

        let mut i = 0usize;
        ctx.mode16 = ctx.round16[ir_b];
        while i < p.blocks[ir_b].insts.len() {
            ctx.cur_inst = i;
            let offset = p.blocks[ir_b].insts[i].machine.offset;
            if let Some(sec) = ctx.sections.get_mut(&ir_b).and_then(|s| s.remove(&i)) {
                let mut secs = vec![sec];
                let mut end = secs[0].end;
                let mut written: HashSet<Value> = secs[0].shapes.keys().copied().collect();
                let mut m16 = ctx.mode16;
                for k in i..end {
                    m16 = crate::emit::lower::round16_after(&p.blocks[ir_b].insts[k], m16);
                }
                if !secs[0].shapes.is_empty()
                    && lower_wave::is_split_exchange(&ctx)
                    && ctx.exchange_pairs >= 2
                {
                    loop {
                        let can_merge = ctx
                            .sections
                            .get(&ir_b)
                            .and_then(|s| s.get(&end))
                            .is_some_and(|next_sec| {
                                !next_sec.shapes.is_empty()
                                    && m16 == ctx.mode16
                                    && lower_wave::section_independent_of(&ctx, next_sec, &written)
                            });
                        if !can_merge {
                            break;
                        }
                        let next_sec = ctx
                            .sections
                            .get_mut(&ir_b)
                            .and_then(|s| s.remove(&end))
                            .expect("checked above");
                        let next_start = end;
                        end = next_sec.end;
                        for k in next_start..end {
                            m16 = crate::emit::lower::round16_after(&p.blocks[ir_b].insts[k], m16);
                        }
                        written.extend(next_sec.shapes.keys().copied());
                        secs.push(next_sec);
                    }
                }
                if lower_wave::lower_wave_sections(&mut ctx, &secs)
                    .map_err(|w| unsup(offset, w))?
                {
                    ctx.mode16 = m16;
                    i = end;
                    continue;
                }
            }
            lower_instruction(&mut ctx, ir_b, i)?;
            ctx.mode16 = crate::emit::lower::round16_after(&p.blocks[ir_b].insts[i], ctx.mode16);
            i += 1;
        }
        if ctx.lds_meet.as_ref().is_some_and(|(_, m)| m[ir_b].exit) {
            let left = ctx
                .split_facts
                .lds_left
                .exit
                .get(ir_b)
                .copied()
                .unwrap_or(false);
            ctx.lds_meetings[usize::from(left)] += 1;
            if !left {
                ctx.group_barrier(ctx.cur, false);
            }
        }
        let end_off = p.blocks[ir_b]
            .insts
            .last()
            .map_or(p.blocks[ir_b].offset, |inst| inst.machine.offset);
        lower_cfg::emit_block_exit(&mut ctx, &cfg, ir_b, &mut sm_edges)
            .map_err(|w| unsup(end_off, w))?;
    }

    ctx.cur_ir = usize::MAX;
    if !sm_edges.is_empty() {
        patch_dispatch_edges(
            &mut ctx,
            cfg.dispatch.as_ref(),
            &sm_edges,
            &sm_data_phis,
            &sm_mask_phis,
            &sm_made_phis,
        )?;
    }
    if cfg.dispatch.is_none() {
        let rpo = lower_cfg::linearize_rpo(&ctx.b, ctx.entry);
        patch_phis(
            &mut ctx,
            &cfg,
            &rpo,
            &data_phis,
            &mask_phi_list,
            &made_phi_list,
        )?;
    }

    let rpo = lower_cfg::linearize_rpo(&ctx.b, ctx.entry);
    ctx.b.demote_non_dominated_ssa(&rpo);
    let workgroup_size = ctx.host_threads();
    let required_subgroup_size = ctx.wave_size;
    let mesh_info = ctx.mesh_info;
    let uses_bda_user_data = ctx.uses_bda_user_data;
    let uses_globals_table = ctx.uses_globals_table;
    let rtas_mask = ctx.rtas_mask;
    let rt_instances_mask = ctx.rt_instances_mask;
    let user_data: Vec<UserData> = ctx.user_reads.values().copied().collect();
    let static_samplers: Vec<StaticSampler> = ctx
        .samplers
        .iter()
        .enumerate()
        .map(|(n, &w)| {
            let mut s = StaticSampler::from_words(w);
            if ctx.cmp_samplers >> n & 1 != 0 {
                s.filter |= 0x80;
            }
            s
        })
        .collect();
    let samplers = ctx.samplers;
    let root_bindings = ctx.root_bindings;
    let root_cbvs = ctx.root_cbvs;
    let root_srvs = ctx.root_srvs;
    let root_uavs = ctx.root_uavs;
    let half_views: Vec<(u8, u32)> = ctx.half_views.into_iter().collect();
    let half_accesses = ctx.half_accesses;
    let lds_meetings = ctx.lds_meetings;
    let constant_reads: Vec<(u8, u32, u32, u32)> = ctx
        .constant_reads
        .into_iter()
        .map(|((slot, off), (end, dyn_n))| (slot, off, end, dyn_n))
        .collect();
    let slot_views: Vec<(u8, u32)> = ctx.slot_entries.into_iter().collect();
    let input_semantics = ctx.input_semantics;
    let output_semantics = ctx.output_semantics;
    let prim_output_semantics = ctx.prim_output_semantics;

    let (spirv, capabilities) = ctx.b.finish(&rpo);
    validate::validate_spirv(&spirv)
        .map_err(|_| ShaderError::Malformed("SPIR-V self-validation failed"))?;

    Ok(SpirvShader {
        stage: native.stage,
        spirv,
        entry_point: "main",
        workgroup_size,
        required_subgroup_size,
        mesh_info,
        uses_bda_user_data,
        uses_globals_table,
        rtas_mask,
        rt_instances_mask,
        capabilities,
        user_data,
        samplers,
        static_samplers,
        root_bindings,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        half_views,
        half_accesses,
        lds_meetings,
        constant_reads,
        slot_views,
        input_semantics,
        output_semantics,
        prim_output_semantics,
    })
}

fn lower_entry_inputs(ctx: &mut LowerCtx<'_>) {
    let io_inputs: HashMap<Value, Input> = ctx.io.inputs.iter().copied().collect();
    let params: HashMap<Value, (usize, u32)> = ctx
        .res
        .params
        .iter()
        .map(|&(v, p, d)| (v, (p, d)))
        .collect();
    let zero = ctx.b.const_u32(0);
    for &(reg, v) in &ctx.p.inputs {
        if let Some(&(param, d)) = params.get(&v) {
            let rp = ctx.native.layout[param];
            let val = match rp.root {
                RootType::ResourceHeap | RootType::SamplerHeap => SVal::U32(zero),
                RootType::Constants | RootType::Table => {
                    let idx = (u32::from(rp.user_data) + d).saturating_sub(ctx.user_first);
                    SVal::U32(ctx.user_word(idx, rp.slot, rp.root, d))
                }
                _ => SVal::Missing("a root descriptor"),
            };
            ctx.vals.insert(v, val);
            continue;
        }
        let val = match reg {
            Reg::S(n) => match io_inputs.get(&v) {
                Some(&input) => lower_io::lower_input(ctx, input),
                None if n <= 105 && ctx.io.initialized_sgprs.is_some_and(|k| n >= k) => {
                    SVal::U32(zero)
                }
                None if n >= crate::ir::PARKED => SVal::U32(zero),
                None => SVal::Missing("a hardware SGPR input"),
            },
            Reg::Scc => SVal::Missing("SCC on entry"),
            Reg::V(_) => match io_inputs.get(&v) {
                Some(&input) => lower_io::lower_input(ctx, input),
                None => SVal::U32(zero),
            },
        };
        ctx.vals.insert(v, val);
    }
}

fn block_has_done_export(ctx: &LowerCtx<'_>, ir_b: usize) -> bool {
    (0..ctx.p.blocks[ir_b].insts.len())
        .any(|i| ctx.exports.get(&(ir_b, i)).is_some_and(|e| e.done))
}

fn lower_instruction(ctx: &mut LowerCtx<'_>, b: usize, i: usize) -> Result<(), ShaderError> {
    let inst = &ctx.p.blocks[b].insts[i];
    let offset = inst.machine.offset;
    let name = inst.name();
    let unsup = |what| ShaderError::Unsupported { offset, what };

    if let Some(s) = sites::Synthetic::of(&inst.machine) {
        return lower_rt::lower_synthetic_rt(ctx, inst, b, i, s).map_err(unsup);
    }

    if matches!(&inst.fields, Fields::Image { .. }) && name.starts_with("image_bvh") {
        let _ = lower_rt::lower_bvh_intersect(ctx, inst).map_err(unsup)?;
        return Ok(());
    }

    let effect = matches!(
        &inst.fields,
        Fields::Exp { .. } | Fields::Flat { .. }
    ) || matches!(&inst.fields, Fields::Sopp { imm } if name == "s_sendmsg" && (imm & 0xF) == GS_ALLOC_REQ)
        || (matches!(&inst.fields, Fields::Buffer { .. } | Fields::Image { .. })
            && (name.contains("store") || name.contains("atomic")))
        || (matches!(&inst.fields, Fields::Ds { .. })
            && !name.starts_with("ds_read")
            && !name.starts_with("ds_swizzle")
            && !name.contains("permute"));

    let res: Result<(), &'static str> = if ctx.split_facts.made_of.evals.contains(&(b, i)) {
        lower_made_instruction(ctx, b, i)
    } else {
        (|| match &inst.fields {
        Fields::Sopp { imm } if name == "s_sendmsg" && (imm & 0xF) == GS_ALLOC_REQ => {
            lower_mesh::lower_gs_alloc_req(ctx, inst)
        }
        Fields::Sopp { .. } if name == "s_barrier" && ctx.no_barrier.contains(&b) => Ok(()),
        Fields::Sopp { .. } if name == "s_barrier" => {
            let include_uav = ctx.writes_uavs || ctx.device_barrier;
            ctx.group_barrier_scoped(ctx.cur, include_uav, ctx.device_barrier);
            Ok(())
        }
        Fields::Sopp { .. } => Ok(()),
        Fields::Exp { .. } => {
            if let Some(&exp) = ctx.exports.get(&(b, i)) {
                let guard = ctx.guard(b, i);
                if ctx.native.stage == HwStage::Ms {
                    lower_mesh::lower_mesh_export(ctx, inst, exp, guard)
                } else {
                    lower_io::lower_export(ctx, inst, exp, guard)
                }
            } else {
                Ok(())
            }
        }
        Fields::Vintrp { .. } => lower_io::lower_interp(ctx, inst, (b, i)),
        Fields::Valu(_) if name.starts_with("v_interp_") => {
            lower_io::lower_interp(ctx, inst, (b, i))
        }
        Fields::Sop { .. } => {
            if lower_alu::lower_salu(ctx, inst)? {
                Ok(())
            } else if inst.writes.iter().any(|(_, v)| {
                ctx.st.masks.contains_key(v) || ctx.st.highs.contains_key(v)
            }) || name.contains("exec")
                || name.contains("vcc")
            {
                lower_mask_salu(ctx, inst);
                Ok(())
            } else {
                Err(name)
            }
        }
        Fields::Valu(v) => {
            if v.dpp.is_some()
                && (name.starts_with("v_cmp_") || name.starts_with("v_cmpx_"))
            {
                Err("a compare with DPP")
            } else if lower_wave::lower_cross_lane(ctx, inst)? {
                Ok(())
            } else {
                if let Some(dpp) = v.dpp {
                    let (x, enable) = lower_wave::lower_dpp(ctx, inst, dpp)?;
                    ctx.src0 = Some(x);
                    ctx.dpp_guard = enable;
                }
                let r = match lower_alu::lower_cvt_pack(ctx, inst) {
                    Ok(true) => Ok(()),
                    Ok(false) => match lower_alu::lower_valu(ctx, inst) {
                        Ok(true) => Ok(()),
                        Ok(false) => Err(name),
                        Err(e) => Err(e),
                    },
                    Err(e) => Err(e),
                };
                ctx.src0 = None;
                ctx.dpp_guard = None;
                r
            }
        }
        Fields::Smem { .. } => {
            if lower_mem::lower_smem(ctx, inst)? {
                Ok(())
            } else {
                Err(name)
            }
        }
        Fields::Buffer { .. } => {
            if lower_mem::lower_buffer(ctx, inst)? {
                Ok(())
            } else {
                Err(name)
            }
        }
        Fields::Image { .. } => {
            if lower_mem::lower_image(ctx, inst)? {
                Ok(())
            } else {
                Err(name)
            }
        }
        Fields::Ds { .. } => {
            if lower_wave::lower_cross_lane(ctx, inst)? {
                Ok(())
            } else if lower_mem::lower_lds(ctx, inst)? {
                Ok(())
            } else {
                Err(name)
            }
        }
        Fields::Flat { .. } => {
            if lower_mem::lower_flat_memory(ctx, inst)? {
                Ok(())
            } else {
                Err(name)
            }
        }
    })()
    };

    match res {
        Ok(()) => Ok(()),
        Err(why) if effect => Err(unsup(why)),
        Err(why) => {
            for &(_, v) in &inst.writes {
                ctx.vals.insert(v, SVal::Missing(why));
                ctx.floats.remove(&v);
            }
            Ok(())
        }
    }
}

fn lower_made_instruction(
    ctx: &mut LowerCtx<'_>,
    b: usize,
    i: usize,
) -> Result<(), &'static str> {
    let inst = &ctx.p.blocks[b].insts[i];
    let name = inst.name();
    let guard = ctx.guard(b, i);
    let operands: Vec<u8> = match &inst.fields {
        Fields::Valu(v) => v
            .src
            .iter()
            .filter_map(|opnd| match *opnd {
                crate::gfx10::Operand::Vector { reg, .. } => Some(reg),
                _ => None,
            })
            .collect(),
        Fields::Buffer {
            addr: crate::gfx10::Operand::Vector { reg, dwords },
            offen,
            idxen,
            ..
        } if *offen || *idxen => (*reg..*reg + *dwords).collect(),
        Fields::Image { addr, .. } => addr
            .iter()
            .flat_map(|opnd| match *opnd {
                crate::gfx10::Operand::Vector { reg, dwords } => reg..reg + dwords,
                _ => 0..0,
            })
            .collect(),
        _ => Vec::new(),
    };
    let mut own: Vec<(Value, Option<SVal>, Option<SpvId>)> = Vec::new();
    for reg in operands {
        if let Some(y) = inst.read(Reg::V(reg))
            && let Some(&m) = ctx.made.get(&y)
            && !own.iter().any(|o| o.0 == y)
        {
            ctx.made_read_vals.insert(y);
            own.push((y, ctx.vals.insert(y, SVal::U32(m)), ctx.floats.remove(&y)));
        }
    }
    ctx.unguarded = true;
    let r = match &inst.fields {
        Fields::Valu(_) => match lower_alu::lower_cvt_pack(ctx, inst) {
            Ok(true) => Ok(()),
            Ok(false) => match lower_alu::lower_valu(ctx, inst) {
                Ok(true) => Ok(()),
                Ok(false) => Err(name),
                Err(e) => Err(e),
            },
            Err(e) => Err(e),
        },
        Fields::Image { .. } => match lower_mem::lower_image(ctx, inst) {
            Ok(true) => Ok(()),
            Ok(false) => Err(name),
            Err(e) => Err(e),
        },
        Fields::Buffer { .. } => match lower_mem::lower_buffer(ctx, inst) {
            Ok(true) => Ok(()),
            Ok(false) => Err(name),
            Err(e) => Err(e),
        },
        _ => Err(name),
    };
    ctx.unguarded = false;
    for (y, prev_val, prev_flt) in own {
        match prev_val {
            Some(v) => {
                ctx.vals.insert(y, v);
            }
            None => {
                ctx.vals.remove(&y);
            }
        }
        match prev_flt {
            Some(f) => {
                ctx.floats.insert(y, f);
            }
            None => {
                ctx.floats.remove(&y);
            }
        }
    }
    r?;
    for &(reg, w) in &inst.writes {
        let Some(SVal::U32(x)) = ctx.vals.get(&w).copied() else {
            return Err("a value made of scalars without a number");
        };
        ctx.made.insert(w, x);
        if let Some(g) = guard {
            let o = inst.read(reg);
            let was_read = o.is_some_and(|v| ctx.read_vals.contains(&v));
            let old = o
                .and_then(|v| ctx.u32_of(v).ok())
                .unwrap_or_else(|| ctx.b.const_u32(0));
            if let Some(v) = o.filter(|_| !was_read) {
                ctx.read_vals.remove(&v);
            }
            let u32_ty = ctx.b.ty_u32();
            let sel = ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[g, x, old]);
            ctx.vals.insert(w, SVal::U32(sel));
            ctx.floats.remove(&w);
        }
    }
    Ok(())
}

fn compute_live_made_phis(ctx: &LowerCtx<'_>) -> HashSet<Value> {
    let mut phi_args: HashMap<Value, &[Value]> = HashMap::new();
    for blk in &ctx.p.blocks {
        for phi in &blk.phis {
            if ctx.split_facts.made_of.makes.contains(&phi.value) {
                phi_args.insert(phi.value, &phi.args);
            }
        }
    }
    let mut live: HashSet<Value> = ctx.made_read_vals.clone();
    let mut work: Vec<Value> = live.iter().copied().collect();
    while let Some(v) = work.pop() {
        if let Some(args) = phi_args.get(&v) {
            for &a in *args {
                if live.insert(a) {
                    work.push(a);
                }
            }
        }
    }
    live
}

fn lower_mask_salu(ctx: &mut LowerCtx<'_>, inst: &Inst) {
    let mut tracked_mask: Option<Bool> = None;
    for &(reg, v) in &inst.writes {
        if let Some(&cond) = ctx.st.masks.get(&v) {
            let bit = ctx.eval_bool(cond);
            ctx.lane_bits.insert(v, bit);
            ctx.vals.insert(v, SVal::Missing("a lane mask"));
            tracked_mask = Some(cond);
        } else if reg != Reg::Scc {
            ctx.vals.insert(v, SVal::Missing("a lane mask"));
        }
    }
    if let Some(scc) = inst.write(Reg::Scc) {
        if let Some(cond) = tracked_mask {
            ctx.mask_scc.insert(scc, cond);
        }
        ctx.vals.insert(scc, SVal::Missing("SCC of a mask op"));
    }
}

fn compute_live_phis(ctx: &LowerCtx<'_>) -> HashSet<Value> {
    let mut phi_args: HashMap<Value, &[Value]> = HashMap::new();
    for blk in &ctx.p.blocks {
        for phi in &blk.phis {
            phi_args.insert(phi.value, &phi.args);
        }
    }
    let mut live: HashSet<Value> = ctx.read_vals.clone();
    let mut work: Vec<Value> = live.iter().copied().collect();
    while let Some(v) = work.pop() {
        if let Some(args) = phi_args.get(&v) {
            for &a in *args {
                if live.insert(a) {
                    work.push(a);
                }
            }
        }
        let lo = ctx.st.highs.get(&v).copied().unwrap_or(v);
        if let Some(&m) = ctx.st.masks.get(&lo) {
            for atom in ctx.st.bools.support(m) {
                if !matches!(atom, Atom::Phi(_) | Atom::QuadLive(_) | Atom::Constant(_)) {
                    for dep in atom.values() {
                        if live.insert(dep) {
                            work.push(dep);
                        }
                    }
                }
            }
        }
        if let Some(&cond) = ctx.mask_scc.get(&v) {
            for atom in ctx.st.bools.support(cond) {
                if !matches!(atom, Atom::Phi(_) | Atom::QuadLive(_) | Atom::Constant(_)) {
                    for dep in atom.values() {
                        if live.insert(dep) {
                            work.push(dep);
                        }
                    }
                }
            }
        }
    }
    live
}

fn patch_phis(
    ctx: &mut LowerCtx<'_>,
    cfg: &lower_cfg::CfgPlan,
    rpo: &[BlockId],
    data_phis: &[(SpvId, usize, usize, bool)],
    mask_phi_list: &[(SpvId, usize, usize)],
    made_phi_list: &[(SpvId, usize, usize)],
) -> Result<(), ShaderError> {
    let mut spv_preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    for &blk in rpo {
        for &succ in ctx.b.block_successors(blk) {
            spv_preds.entry(succ).or_default().push(blk);
        }
    }

    let imm_pred_for = |ctx: &LowerCtx<'_>, q: usize, ir_b: usize, spv_b: BlockId| -> Option<BlockId> {
        let tail_q = ctx.tail_map.get(q).copied().flatten()?;
        let mut cur = cfg.resolve_edge_target(q, ir_b);
        if cur == spv_b {
            return Some(tail_q);
        }
        for _ in 0..8 {
            let succs = ctx.b.block_successors(cur);
            if succs.len() == 1 && succs[0] == spv_b {
                return Some(cur);
            }
            if succs.len() == 1 {
                cur = succs[0];
            } else {
                break;
            }
        }
        Some(tail_q)
    };

    for &(phi_id, ir_b, pi) in mask_phi_list {
        let spv_b = cfg.ir_block(ir_b).expect("reachable");
        let phi = &ctx.p.blocks[ir_b].phis[pi];
        let args = ctx.st.phi_masks.get(&phi.value);
        let mut by_pred: HashMap<BlockId, SpvId> = HashMap::new();
        if let Some(mask_args) = args {
            for (n, &q) in ctx.p.blocks[ir_b].preds.iter().enumerate() {
                let Some(pred_blk) = imm_pred_for(ctx, q, ir_b, spv_b) else {
                    continue;
                };
                let saved = ctx.cur;
                if let Some(tail_q) = ctx.tail_map.get(q).copied().flatten() {
                    ctx.cur = tail_q;
                }
                let bit = ctx.eval_bool(mask_args[n]);
                ctx.cur = saved;
                by_pred.entry(pred_blk).or_insert(bit);
            }
        }
        let actual_preds = spv_preds.get(&spv_b).cloned().unwrap_or_default();
        let incoming: Vec<(SpvId, BlockId)> = actual_preds
            .into_iter()
            .map(|p_blk| {
                let val = by_pred
                    .get(&p_blk)
                    .copied()
                    .unwrap_or_else(|| ctx.b.const_bool(false));
                (val, p_blk)
            })
            .collect();
        ctx.b.set_phi_operands(spv_b, phi_id, &incoming);
    }

    if !made_phi_list.is_empty() {
        let live_made = compute_live_made_phis(ctx);
        for &(phi_id, ir_b, pi) in made_phi_list {
            let spv_b = cfg.ir_block(ir_b).expect("reachable");
            let phi = &ctx.p.blocks[ir_b].phis[pi];
            let is_live = live_made.contains(&phi.value);
            let mut by_pred: HashMap<BlockId, SpvId> = HashMap::new();
            for (n, &q) in ctx.p.blocks[ir_b].preds.iter().enumerate() {
                let Some(pred_blk) = imm_pred_for(ctx, q, ir_b, spv_b) else {
                    continue;
                };
                let arg = phi.args[n];
                let val = match ctx.made.get(&arg).copied() {
                    Some(v) => v,
                    None if !is_live => ctx.b.const_u32(0),
                    None => {
                        return Err(ShaderError::Unsupported {
                            offset: ctx.p.blocks[ir_b].offset,
                            what: "a join of values made of scalars without a number",
                        });
                    }
                };
                by_pred.entry(pred_blk).or_insert(val);
            }
            let actual_preds = spv_preds.get(&spv_b).cloned().unwrap_or_default();
            let incoming: Vec<(SpvId, BlockId)> = actual_preds
                .into_iter()
                .map(|p_blk| {
                    let val = by_pred
                        .get(&p_blk)
                        .copied()
                        .unwrap_or_else(|| ctx.b.const_u32(0));
                    (val, p_blk)
                })
                .collect();
            ctx.b.set_phi_operands(spv_b, phi_id, &incoming);
        }
    }

    let live_phis = compute_live_phis(ctx);
    let mut pending_masks: Vec<Value> = Vec::new();
    for &(_, ir_b, pi, is_bool) in data_phis {
        if is_bool {
            continue;
        }
        let spv_b = cfg.ir_block(ir_b).expect("reachable");
        let phi = &ctx.p.blocks[ir_b].phis[pi];
        if !live_phis.contains(&phi.value) {
            continue;
        }
        for (n, &q) in ctx.p.blocks[ir_b].preds.iter().enumerate() {
            if imm_pred_for(ctx, q, ir_b, spv_b).is_none() {
                continue;
            }
            let arg = phi.args[n];
            if matches!(ctx.get(arg), SVal::Missing(_)) {
                pending_masks.push(arg);
            }
        }
    }
    ctx.prebatch_mask_dwords(&pending_masks);

    for &(phi_id, ir_b, pi, is_bool) in data_phis {
        let spv_b = cfg.ir_block(ir_b).expect("reachable");
        let phi = &ctx.p.blocks[ir_b].phis[pi];
        let phi_live = live_phis.contains(&phi.value);
        let mut by_pred: HashMap<BlockId, SpvId> = HashMap::new();
        for (n, &q) in ctx.p.blocks[ir_b].preds.iter().enumerate() {
            let Some(pred_blk) = imm_pred_for(ctx, q, ir_b, spv_b) else {
                continue;
            };
            let arg = phi.args[n];
            let saved = ctx.cur;
            if let Some(tail_q) = ctx.tail_map.get(q).copied().flatten() {
                ctx.cur = tail_q;
            }
            let val = if !phi_live && matches!(ctx.get(arg), SVal::Missing(_)) {
                if is_bool {
                    ctx.b.const_bool(false)
                } else {
                    ctx.b.const_u32(0)
                }
            } else if is_bool {
                ctx.bool_of(arg).unwrap_or_else(|_| ctx.b.const_bool(false))
            } else {
                ctx.u32_of(arg).unwrap_or_else(|_| ctx.b.const_u32(0))
            };
            ctx.cur = saved;
            by_pred.entry(pred_blk).or_insert(val);
        }
        let actual_preds = spv_preds.get(&spv_b).cloned().unwrap_or_default();
        let incoming: Vec<(SpvId, BlockId)> = actual_preds
            .into_iter()
            .map(|p_blk| {
                let val = by_pred.get(&p_blk).copied().unwrap_or_else(|| {
                    if is_bool {
                        ctx.b.const_bool(false)
                    } else {
                        ctx.b.const_u32(0)
                    }
                });
                (val, p_blk)
            })
            .collect();
        ctx.b.set_phi_operands(spv_b, phi_id, &incoming);
    }
    Ok(())
}

fn patch_dispatch_edges(
    ctx: &mut LowerCtx<'_>,
    d: Option<&lower_cfg::DispatchPlan>,
    edges: &[lower_cfg::DispatchEdge],
    sm_data_phis: &HashMap<usize, Vec<(SpvId, usize, bool)>>,
    sm_mask_phis: &HashMap<usize, Vec<(SpvId, usize)>>,
    sm_made_phis: &HashMap<usize, Vec<(SpvId, usize)>>,
) -> Result<(), ShaderError> {
    for edge in edges {
        ctx.set_cur(edge.edge_block);
        let pred_idx = ctx.p.blocks[edge.to_ir]
            .preds
            .iter()
            .position(|&p| p == edge.from_ir);
        let mut stores: Vec<(SpvId, SpvId)> = Vec::new();
        if let Some(n) = pred_idx
            && let Some(mphis) = sm_mask_phis.get(&edge.to_ir)
        {
            for &(var, pi) in mphis {
                let phi_val = ctx.p.blocks[edge.to_ir].phis[pi].value;
                let bit = match ctx
                    .st
                    .phi_masks
                    .get(&phi_val)
                    .and_then(|args| args.get(n).copied())
                {
                    Some(b) => ctx.eval_bool(b),
                    None => ctx.b.const_bool(false),
                };
                stores.push((var, bit));
            }
        }
        for (var, val) in stores {
            ctx.b.emit(ctx.cur, op::STORE, &[var, val]);
        }
    }

    let live_made = if sm_made_phis.is_empty() {
        HashSet::new()
    } else {
        compute_live_made_phis(ctx)
    };
    let live_phis = compute_live_phis(ctx);
    let mut pending_masks: Vec<Value> = Vec::new();
    for edge in edges {
        let Some(n) = ctx.p.blocks[edge.to_ir]
            .preds
            .iter()
            .position(|&p| p == edge.from_ir)
        else {
            continue;
        };
        if let Some(dphis) = sm_data_phis.get(&edge.to_ir) {
            for &(_, pi, is_bool) in dphis {
                if is_bool {
                    continue;
                }
                let phi = &ctx.p.blocks[edge.to_ir].phis[pi];
                if !live_phis.contains(&phi.value) {
                    continue;
                }
                let arg = phi.args[n];
                if matches!(ctx.get(arg), SVal::Missing(_)) {
                    pending_masks.push(arg);
                }
            }
        }
    }
    ctx.prebatch_mask_dwords(&pending_masks);

    for edge in edges {
        ctx.set_cur(edge.edge_block);
        let pred_idx = ctx.p.blocks[edge.to_ir]
            .preds
            .iter()
            .position(|&p| p == edge.from_ir);
        let mut stores: Vec<(SpvId, SpvId)> = Vec::new();
        if let Some(n) = pred_idx
            && let Some(dphis) = sm_data_phis.get(&edge.to_ir)
        {
            for &(var, pi, is_bool) in dphis {
                let phi = &ctx.p.blocks[edge.to_ir].phis[pi];
                let arg = phi.args[n];
                let val = if !live_phis.contains(&phi.value)
                    && matches!(ctx.get(arg), SVal::Missing(_))
                {
                    if is_bool {
                        ctx.b.const_bool(false)
                    } else {
                        ctx.b.const_u32(0)
                    }
                } else if is_bool {
                    ctx.bool_of(arg).unwrap_or_else(|_| ctx.b.const_bool(false))
                } else {
                    ctx.u32_of(arg).unwrap_or_else(|_| ctx.b.const_u32(0))
                };
                stores.push((var, val));
            }
        }
        if let Some(n) = pred_idx
            && let Some(mphis) = sm_made_phis.get(&edge.to_ir)
        {
            for &(var, pi) in mphis {
                let phi = &ctx.p.blocks[edge.to_ir].phis[pi];
                let arg = phi.args[n];
                let val = match ctx.made.get(&arg).copied() {
                    Some(v) => v,
                    None if !live_made.contains(&phi.value) => ctx.b.const_u32(0),
                    None => {
                        return Err(ShaderError::Unsupported {
                            offset: ctx.p.blocks[edge.to_ir].offset,
                            what: "a join of values made of scalars without a number",
                        });
                    }
                };
                stores.push((var, val));
            }
        }
        for (var, val) in stores {
            ctx.b.emit(ctx.cur, op::STORE, &[var, val]);
        }
        if let Some(d) = d {
            let next_state = ctx.b.const_u32(edge.to_ir as u32);
            ctx.b.emit(ctx.cur, op::STORE, &[d.state_var, next_state]);
        }
        ctx.b.terminate_branch(ctx.cur, edge.next_block);
    }
    Ok(())
}

pub fn quad_mask_ps_spirv(first: &[u8]) -> Result<SpirvShader, ShaderError> {
    let c = Container::parse(first)?;
    let outputs = match c.part(FourCC::OSG1) {
        Some(part) => crate::emit::signature(part.data)?,
        None => Vec::new(),
    };
    let position = outputs
        .into_iter()
        .find(|e| e.kind == 3)
        .ok_or(ShaderError::Malformed(
            "a first stage that writes no position",
        ))?;

    let mut b = SpvBuilder::new(exec_model::FRAGMENT);
    b.add_exec_mode(exec_mode::ORIGIN_UPPER_LEFT, &[]);
    b.require_cap(cap::DEMOTE_TO_HELPER_INVOCATION);

    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let bool_ty = b.ty_bool();
    let v4_f32 = b.ty_vec(ScalarTy::F32, 4);

    let arr_ty = b.ty(TypeKey::ArrayStrided(u32_ty, PUSH_CONSTANTS_SIZE / 4, 4));
    let st_ty = b.ty(TypeKey::Struct {
        fields: vec![arr_ty],
        block: true,
        offsets: vec![0],
    });
    let pc_ptr_ty = b.ty_ptr(storage::PUSH_CONSTANT, st_ty);
    let pc_var = b.add_global_var(pc_ptr_ty, storage::PUSH_CONSTANT);

    let fc_ptr_ty = b.ty_ptr(storage::INPUT, v4_f32);
    let fc_var = b.add_global_var(fc_ptr_ty, storage::INPUT);
    b.decorate(fc_var, dec::BUILTIN, &[builtin::FRAG_COORD]);

    let entry = b.new_block();
    let then_blk = b.new_block();
    let merge_blk = b.new_block();

    let ptr_pc_u32 = b.ty_ptr(storage::PUSH_CONSTANT, u32_ty);
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let ud_idx = b.const_u32(PC_OFF_PS_UD / 4);
    let mask_ptr = b.emit_res(entry, op::ACCESS_CHAIN, ptr_pc_u32, &[pc_var, c0, ud_idx]);
    let mask = b.emit_res(entry, op::LOAD, u32_ty, &[mask_ptr]);

    let fc = b.emit_res(entry, op::LOAD, v4_f32, &[fc_var]);
    let fx = b.emit_res(entry, op::COMPOSITE_EXTRACT, f32_ty, &[fc, 0]);
    let fy = b.emit_res(entry, op::COMPOSITE_EXTRACT, f32_ty, &[fc, 1]);
    let ix = b.emit_res(entry, op::CONVERT_F_TO_U, u32_ty, &[fx]);
    let iy = b.emit_res(entry, op::CONVERT_F_TO_U, u32_ty, &[fy]);
    let px = b.emit_res(entry, op::BITWISE_AND, u32_ty, &[ix, c1]);
    let py = b.emit_res(entry, op::BITWISE_AND, u32_ty, &[iy, c1]);
    let py_sh = b.emit_res(entry, op::SHIFT_LEFT_LOGICAL, u32_ty, &[py, c1]);
    let bit = b.emit_res(entry, op::BITWISE_OR, u32_ty, &[px, py_sh]);
    let shifted = b.emit_res(entry, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[mask, bit]);
    let keep = b.emit_res(entry, op::BITWISE_AND, u32_ty, &[shifted, c1]);
    let kill = b.emit_res(entry, op::I_EQUAL, bool_ty, &[keep, c0]);

    b.terminate_selection(entry, kill, then_blk, merge_blk, merge_blk);
    b.emit(then_blk, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
    b.terminate_branch(then_blk, merge_blk);
    b.terminate_return(merge_blk);

    let rpo = lower_cfg::linearize_rpo(&b, entry);
    let (spirv, capabilities) = b.finish(&rpo);
    validate::validate_spirv(&spirv)
        .map_err(|_| ShaderError::Malformed("quad_mask_ps_spirv self-validation failed"))?;

    let pos_sem = IoSemantic {
        name: position.name,
        index: position.index,
        kind: position.kind,
        comp: position.comp,
        row: position.row.unwrap_or(0),
        col: position.col,
        cols: position.cols,
        location: position.row.unwrap_or(0),
        component: position.col,
        per_primitive: false,
        var_id: fc_var,
    };

    Ok(SpirvShader {
        stage: HwStage::Ps,
        spirv,
        entry_point: "main",
        workgroup_size: None,
        required_subgroup_size: None,
        mesh_info: None,
        uses_bda_user_data: false,
        uses_globals_table: false,
        rtas_mask: 0,
        rt_instances_mask: 0,
        capabilities,
        user_data: vec![UserData {
            index: 0,
            slot: 0,
            root: RootType::Other(crate::emit::USER_QUAD_MASK),
            dword: 0,
        }],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_bindings: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        input_semantics: vec![pos_sem],
        output_semantics: Vec::new(),
        prim_output_semantics: Vec::new(),
    })
}

pub fn spirv_sources() -> &'static [&'static str] {
    &[
        include_str!("builder.rs"),
        include_str!("lower_alu.rs"),
        include_str!("lower_cfg.rs"),
        include_str!("lower_io.rs"),
        include_str!("lower_mem.rs"),
        include_str!("lower_mesh.rs"),
        include_str!("lower_rt.rs"),
        include_str!("lower_wave.rs"),
        include_str!("mod.rs"),
        include_str!("opt.rs"),
        include_str!("types.rs"),
        include_str!("validate.rs"),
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

fn program_writes_uavs(p: &Program) -> bool {
    p.blocks.iter().any(|blk| {
        blk.insts.iter().any(|inst| {
            let name = inst.name();
            name.starts_with("image_store")
                || name.starts_with("image_atomic")
                || name.starts_with("buffer_store")
                || name.starts_with("buffer_atomic")
                || name.starts_with("tbuffer_store")
                || name.starts_with("global_store")
                || name.starts_with("global_atomic")
                || name.starts_with("flat_store")
                || name.starts_with("flat_atomic")
        })
    })
}

fn program_needs_device_barrier(p: &Program, native: &NativeProgram) -> bool {
    let mut has_barrier = false;
    for blk in &p.blocks {
        for inst in &blk.insts {
            let name = inst.name();
            if name == "s_barrier" {
                has_barrier = true;
            }
            if name.starts_with("image_atomic")
                || name.starts_with("buffer_atomic")
                || name.starts_with("global_atomic")
                || name.starts_with("flat_atomic")
                || matches!(
                    name,
                    "buffer_gl0_inv"
                        | "buffer_gl1_inv"
                        | "s_gl1_inv"
                        | "s_dcache_inv"
                        | "s_dcache_wb"
                        | "ds_gws_barrier"
                )
                || name.starts_with("s_dcache_discard")
            {
                return true;
            }
            let coherent = match &inst.fields {
                Fields::Buffer { cache, .. }
                | Fields::Image { cache, .. }
                | Fields::Flat { cache, .. }
                | Fields::Smem { cache, .. } => {
                    cache.glc || cache.dlc || (cache.slc && name.contains("store"))
                }
                Fields::Ds { gds, .. } => *gds,
                _ => false,
            };
            if coherent {
                return true;
            }
        }
    }
    if has_barrier
        && let Ok(raw) = crate::gfx10::decode(&native.code)
        && raw.iter().any(|inst| inst.name() == Some("s_waitcnt_vscnt"))
    {
        return true;
    }
    false
}

impl<'a> LowerCtx<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        native: &'a NativeProgram,
        p: &'a Program,
        st: &'a Structured,
        io: &'a Io,
        res: &'a Resources,
        inputs: Vec<SigElement>,
        outputs: Vec<SigElement>,
        prims: Vec<SigElement>,
        mesh_stride: u32,
        opts: SpirvOptions,
        rules: by_hash::Rules,
    ) -> Self {
        let model = match native.stage {
            HwStage::Vs => exec_model::VERTEX,
            HwStage::Ps => exec_model::FRAGMENT,
            HwStage::Cs => exec_model::GL_COMPUTE,
            HwStage::Ms => exec_model::MESH_EXT,
            _ => exec_model::GL_COMPUTE,
        };
        let mut b = SpvBuilder::new(model);
        let entry = b.new_block();

        let mut def_block = HashMap::new();
        for (bi, blk) in p.blocks.iter().enumerate() {
            for phi in &blk.phis {
                def_block.insert(phi.value, bi);
            }
            for inst in &blk.insts {
                for &(_, v) in &inst.writes {
                    def_block.insert(v, bi);
                }
            }
        }

        let descriptors = res
            .descriptors
            .iter()
            .map(|d| ((d.site, d.role == Role::Sampler), &d.source))
            .collect();
        let scalar = res.scalar.iter().map(|&(s, a)| (s, a)).collect();
        let exports = io.exports.iter().map(|e| (e.site, e)).collect();
        let interps = io.interps.iter().map(|(s, i)| (*s, i)).collect();

        let (threads, mesh_info) = match &native.io {
            StageIo::Cs(cs) => (Some(cs.threads), None),
            StageIo::Ms(ms) => (
                Some([ms.threads, 1, 1]),
                Some(SpirvMeshInfo {
                    max_vertices: ms.max_vertices,
                    max_primitives: ms.max_primitives,
                    topology: 2,
                }),
            ),
            _ => (None, None),
        };
        let lds_dwords = match &native.io {
            StageIo::Cs(cs) => cs.lds_bytes().div_ceil(4),
            StageIo::Ms(ms) => ms.lds_bytes.div_ceil(4),
            _ => 0,
        };
        let user_first = if crate::spill::is_spilled(native) {
            16
        } else {
            0
        };
        let n_blocks = p.blocks.len();

        let mut no_barrier = HashSet::new();
        if let StageIo::Ms(ms) = &native.io {
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut index = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                index[b] = n;
            }
            let idom = crate::ir::idoms(&p.blocks, &order, &index);
            let alloc: Vec<usize> = (0..p.blocks.len())
                .filter(|&b| {
                    p.blocks[b].insts.iter().any(|i| {
                        i.name() == "s_sendmsg"
                            && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
                    })
                })
                .collect();
            for &b in &order {
                let mut d = b;
                let dominated = loop {
                    if alloc.contains(&d) {
                        break true;
                    }
                    if idom[d] == d || idom[d] == usize::MAX {
                        break false;
                    }
                    d = idom[d];
                };
                if ms.lds_bytes == 0 || dominated {
                    no_barrier.insert(b);
                }
            }
        }
        Self {
            b,
            entry,
            cur: entry,
            native,
            p,
            st,
            io,
            res,
            opts,
            inputs,
            outputs,
            prims,
            mesh_stride,
            rules,
            block_map: vec![None; n_blocks],
            tail_map: vec![None; n_blocks],
            vals: HashMap::new(),
            floats: HashMap::new(),
            bools: HashMap::new(),
            reordered: Reordered::new(&st.bools),
            lane_bits: HashMap::new(),
            mask_phis: HashMap::new(),
            ballots: HashMap::new(),
            balloting: HashSet::new(),
            def_block,
            cur_ir: 0,
            cur_inst: 0,
            src0: None,
            dpp_guard: None,
            unguarded: false,
            mode16: Some(0),
            round16: crate::emit::lower::round16(p),
            abort: None,
            exported: vec![false; n_blocks],
            descriptors,
            scalar,
            exports,
            interps,
            sections: HashMap::new(),
            section_out: HashSet::new(),
            pc_var: None,
            globals_bda: None,
            root_bda: None,
            zero_va: None,
            sink_va: None,
            bda_desc_cache: HashMap::new(),
            uses_bda_user_data: false,
            uses_globals_table: false,
            user_first,
            user_reads: BTreeMap::new(),
            samplers: Vec::new(),
            cmp_samplers: 0,
            root_bindings: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            rtas_mask: 0,
            rt_instances_mask: 0,
            ordered_views: false,
            writes_uavs: program_writes_uavs(p),
            device_barrier: program_needs_device_barrier(p, native),
            half_views: BTreeSet::new(),
            half_accesses: 0,
            constant_reads: BTreeMap::new(),
            slot_entries: BTreeSet::new(),
            set0_vars: HashMap::new(),
            static_sampler_vars: HashMap::new(),
            lds_dwords,
            lds_var_id: None,
            threads,
            wave_size: None,
            console_lanes: false,
            split_lds: false,
            lds_meet: None,
            split_facts: lower_wave::SplitFacts::default(),
            made: HashMap::new(),
            made_read_vals: HashSet::new(),
            lds_meetings: [0; 2],
            exchange: None,
            exchange_pairs: 1,
            lane_batch: HashMap::new(),
            mask_scc: HashMap::new(),
            scc_evaling: HashSet::new(),
            read_vals: HashSet::new(),
            in_guard: 0,
            pre_guard_block: None,
            clane: None,
            pair: None,
            no_barrier,
            flat_tid: None,
            input_semantics: Vec::new(),
            output_semantics: Vec::new(),
            prim_output_semantics: Vec::new(),
            builtin_vars: HashMap::new(),
            io_input_vars: HashMap::new(),
            io_output_vars: HashMap::new(),
            io_prim_vars: HashMap::new(),
            mesh_info,
            depth_mode: None,
            early_depth: false,
            open_queries: HashMap::new(),
            code_table: None,
        }
    }

    pub fn cur(&self) -> BlockId {
        self.cur
    }

    pub fn set_cur(&mut self, block: BlockId) {
        self.cur = block;
    }

    pub fn get(&self, v: Value) -> SVal {
        self.vals
            .get(&v)
            .copied()
            .unwrap_or(SVal::Missing("undefined value"))
    }

    pub fn u32_of(&mut self, v: Value) -> Result<SpvId, &'static str> {
        self.read_vals.insert(v);
        match self.get(v) {
            SVal::U32(id) => Ok(id),
            SVal::Bool(id) => {
                let u32_ty = self.b.ty_u32();
                let one = self.b.const_u32(1);
                let zero = self.b.const_u32(0);
                Ok(self
                    .b
                    .emit_res(self.cur, op::SELECT, u32_ty, &[id, one, zero]))
            }
            SVal::Missing(why) => {
                if self.st.masks.contains_key(&v) || self.st.highs.contains_key(&v) {
                    return self.mask_dword(v);
                }
                if self.mask_scc.contains_key(&v) {
                    let b = self.mask_scc_bool(v)?;
                    let u32_ty = self.b.ty_u32();
                    let one = self.b.const_u32(1);
                    let zero = self.b.const_u32(0);
                    return Ok(self
                        .b
                        .emit_res(self.cur, op::SELECT, u32_ty, &[b, one, zero]));
                }
                Err(why)
            }
        }
    }

    pub fn bool_of(&mut self, v: Value) -> Result<SpvId, &'static str> {
        self.read_vals.insert(v);
        match self.get(v) {
            SVal::Bool(id) => Ok(id),
            SVal::U32(id) => {
                let bool_ty = self.b.ty_bool();
                let zero = self.b.const_u32(0);
                Ok(self
                    .b
                    .emit_res(self.cur, op::I_NOT_EQUAL, bool_ty, &[id, zero]))
            }
            SVal::Missing(why) => {
                if self.st.masks.contains_key(&v) || self.st.highs.contains_key(&v) {
                    let w = self.mask_dword(v)?;
                    let bool_ty = self.b.ty_bool();
                    let zero = self.b.const_u32(0);
                    return Ok(self
                        .b
                        .emit_res(self.cur, op::I_NOT_EQUAL, bool_ty, &[w, zero]));
                }
                if self.mask_scc.contains_key(&v) {
                    return self.mask_scc_bool(v);
                }
                Err(why)
            }
        }
    }

    fn mask_scc_bool(&mut self, v: Value) -> Result<SpvId, &'static str> {
        let &cond = self.mask_scc.get(&v).ok_or("SCC of a mask op")?;
        let made = self.def_block.get(&v).copied();
        if lower_wave::is_split_exchange(self)
            && !made.is_none_or(|b| lower_wave::all_lanes(self, b))
        {
            crate::emit::lower::need(made.unwrap_or(0));
            return Err("SCC of a mask op where not every lane runs");
        }
        if !self.scc_evaling.insert(v) {
            return Err("SCC of a mask op depending on itself");
        }
        let at = match made {
            None => self.entry,
            Some(b) if b == self.cur_ir => {
                if self.in_guard > 0 {
                    self.pre_guard_block.unwrap_or(self.cur)
                } else {
                    self.cur
                }
            }
            Some(b) => match self.tail_map.get(b).copied().flatten() {
                Some(t) => t,
                None => {
                    self.scc_evaling.remove(&v);
                    return Err("SCC of an unlowered mask op");
                }
            },
        };
        let was_cur = at == self.cur;
        let saved = self.cur;
        self.cur = at;
        let bit = self.eval_bool(cond);
        let at = if was_cur { self.cur } else { at };
        if !was_cur {
            self.cur = saved;
        }
        self.scc_evaling.remove(&v);
        let any = lower_wave::lower_wide_branch_cond(self, at, bit, true);
        self.vals.insert(v, SVal::Bool(any));
        Ok(any)
    }

    pub fn prebatch_mask_dwords(&mut self, values: &[Value]) {
        if !lower_wave::is_split_exchange(self) || self.exchange_pairs < 2 {
            return;
        }
        let mut by_block: BTreeMap<BlockId, Vec<Value>> = BTreeMap::new();
        let mut seen: HashSet<Value> = HashSet::new();
        for &v in values {
            let lo = self.st.highs.get(&v).copied().unwrap_or(v);
            if !seen.insert(lo) || self.ballots.contains_key(&lo) {
                continue;
            }
            if !self.st.masks.contains_key(&lo) {
                continue;
            }
            let made = self.def_block.get(&lo).copied();
            let whole = self.exchange.is_some()
                && made.is_none_or(|b| lower_wave::all_lanes(self, b));
            if !self.st.active.contains(&lo) && !whole {
                continue;
            }
            if let Some((_, false, ref all)) = self.exchange {
                let ok = made.is_none_or(|b| all.get(b).copied().unwrap_or(false));
                if !ok {
                    continue;
                }
            }
            let Some(at) = (match made {
                None => Some(self.entry),
                Some(b) if b == self.cur_ir => Some(if self.in_guard > 0 {
                    self.pre_guard_block.unwrap_or(self.cur)
                } else {
                    self.cur
                }),
                Some(b) => self.tail_map.get(b).copied().flatten(),
            }) else {
                continue;
            };
            by_block.entry(at).or_default().push(lo);
        }
        for (at, los) in by_block {
            if los.len() < 2 {
                continue;
            }
            self.b.require_cap(cap::GROUP_NON_UNIFORM);
            self.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
            let u32_ty = self.b.ty_u32();
            let v4_u32 = self.b.ty_vec(ScalarTy::U32, 4);
            let sg = self.b.const_u32(scope::SUBGROUP);
            let mut ready: Vec<(Value, SpvId)> = Vec::with_capacity(los.len());
            for lo in los {
                if self.ballots.contains_key(&lo) {
                    continue;
                }
                let Some(&m) = self.st.masks.get(&lo) else {
                    continue;
                };
                if !self.balloting.insert(lo) {
                    continue;
                }
                let saved = self.cur;
                self.cur = at;
                let bit = self.eval_bool(m);
                self.cur = saved;
                self.balloting.remove(&lo);
                if self.ballots.contains_key(&lo) {
                    continue;
                }
                let ballot = self
                    .b
                    .emit_res(at, op::GROUP_NON_UNIFORM_BALLOT, v4_u32, &[sg, bit]);
                let lo_half = self
                    .b
                    .emit_res(at, op::COMPOSITE_EXTRACT, u32_ty, &[ballot, 0]);
                ready.push((lo, lo_half));
            }
            if ready.is_empty() {
                continue;
            }
            let mines: Vec<SpvId> = ready.iter().map(|&(_, h)| h).collect();
            let mut at_mut = at;
            let ex = lower_wave::exchange_halves_batch(self, &mut at_mut, &mines);
            for ((lo, _), xy) in ready.into_iter().zip(ex) {
                self.ballots.insert(lo, xy);
            }
        }
    }

    fn mask_dword(&mut self, v: Value) -> Result<SpvId, &'static str> {
        let (lo, high) = match self.st.highs.get(&v) {
            Some(&lo) => (lo, true),
            None => (v, false),
        };
        let &m = self.st.masks.get(&lo).ok_or("a lane mask")?;
        let made = self.def_block.get(&lo).copied();
        let whole = self.exchange.is_some()
            && made.is_none_or(|b| lower_wave::all_lanes(self, b));
        if !self.st.active.contains(&lo) && !whole {
            if self.exchange.is_some() {
                crate::emit::lower::need(made.unwrap_or(0));
            }
            return Err(crate::emit::lower::MASK_ELSEWHERE);
        }
        let (x, y) = match self.ballots.get(&lo) {
            Some(&xy) => xy,
            None => {
                let at = match self.def_block.get(&lo) {
                    None => self.entry,
                    Some(&b) if b == self.cur_ir => {
                        if self.in_guard > 0 {
                            self.pre_guard_block.unwrap_or(self.cur)
                        } else {
                            self.cur
                        }
                    }
                    Some(&b) => self.tail_map.get(b).copied().flatten().unwrap_or(self.cur),
                };
                if !self.balloting.insert(lo) {
                    return Err("a lane mask whose lanes depend on its own value");
                }
                let was_cur = at == self.cur;
                let saved = self.cur;
                self.cur = at;
                let bit = self.eval_bool(m);
                let at = if was_cur { self.cur } else { at };
                if !was_cur {
                    self.cur = saved;
                }
                self.balloting.remove(&lo);

                self.b.require_cap(cap::GROUP_NON_UNIFORM);
                self.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
                let u32_ty = self.b.ty_u32();
                let v4_u32 = self.b.ty_vec(ScalarTy::U32, 4);
                let sg = self.b.const_u32(scope::SUBGROUP);
                let ballot = self
                    .b
                    .emit_res(at, op::GROUP_NON_UNIFORM_BALLOT, v4_u32, &[sg, bit]);
                let mut xy = (
                    self.b
                        .emit_res(at, op::COMPOSITE_EXTRACT, u32_ty, &[ballot, 0]),
                    self.b
                        .emit_res(at, op::COMPOSITE_EXTRACT, u32_ty, &[ballot, 1]),
                );
                if self.exchange.is_some() {
                    if let Some((_, false, ref all)) = self.exchange {
                        let ok = match self.def_block.get(&lo) {
                            None => true,
                            Some(&b) => all.get(b).copied().unwrap_or(false),
                        };
                        if !ok {
                            if let Some(&b) = self.def_block.get(&lo) {
                                crate::emit::lower::need(b);
                            }
                            return Err("a lane mask ballot where not every lane runs");
                        }
                    }
                    let mut at_mut = at;
                    xy = lower_wave::exchange_halves(self, &mut at_mut, xy.0);
                }
                self.ballots.insert(lo, xy);
                xy
            }
        };
        Ok(if high { y } else { x })
    }

    pub fn as_f32(&mut self, id: SpvId) -> SpvId {
        let f32_ty = self.b.ty_f32();
        self.b.emit_res(self.cur, op::BITCAST, f32_ty, &[id])
    }

    pub fn as_u32(&mut self, id: SpvId) -> SpvId {
        let u32_ty = self.b.ty_u32();
        self.b.emit_res(self.cur, op::BITCAST, u32_ty, &[id])
    }

    pub fn as_i32(&mut self, id: SpvId) -> SpvId {
        let i32_ty = self.b.ty_i32();
        self.b.emit_res(self.cur, op::BITCAST, i32_ty, &[id])
    }

    pub fn write(&mut self, inst: &Inst, reg: Reg, val: SVal) {
        if let Some(v) = inst.write(reg) {
            self.vals.insert(v, val);
        }
    }

    pub fn write_placed(&mut self, v: Value, val: SVal) {
        self.vals.insert(v, val);
    }

    pub fn write_guarded(&mut self, inst: &Inst, reg: Reg, val: SpvId, guard: Option<SpvId>) {
        let Some(dst) = inst.write(reg) else {
            return;
        };
        let out = match (guard, inst.read(reg).and_then(|old| self.u32_of(old).ok())) {
            (Some(g), Some(old)) => {
                let u32_ty = self.b.ty_u32();
                self.b
                    .emit_res(self.cur, op::SELECT, u32_ty, &[g, val, old])
            }
            _ => val,
        };
        self.vals.insert(dst, SVal::U32(out));
    }

    pub fn guard(&mut self, b: usize, i: usize) -> Option<SpvId> {
        let exec = if self.unguarded {
            None
        } else {
            self.st
                .guards
                .get(b)
                .and_then(|g| g.get(i))
                .and_then(|&o| o)
                .filter(|&cond| cond != Bool::TRUE)
                .map(|cond| self.eval_bool(cond))
        };
        match (exec, self.dpp_guard) {
            (Some(g), Some(e)) => {
                let bool_ty = self.b.ty_bool();
                Some(self.b.emit_res(self.cur, op::LOGICAL_AND, bool_ty, &[g, e]))
            }
            (g, e) => g.or(e),
        }
    }

    pub fn eval_bool(&mut self, cond: Bool) -> SpvId {
        if cond == Bool::TRUE {
            return self.b.const_bool(true);
        }
        if cond == Bool::FALSE {
            return self.b.const_bool(false);
        }
        if let Some(&cached) = self.bools.get(&(self.cur, false, cond)) {
            return cached;
        }
        let res = match self.st.bools.node(cond) {
            None => self.b.const_bool(cond == Bool::TRUE),
            Some((atom, lo, hi)) => {
                let a = self.eval_atom(atom);
                let bool_ty = self.b.ty_bool();
                match (lo, hi) {
                    (Bool::FALSE, Bool::TRUE) => a,
                    (Bool::TRUE, Bool::FALSE) => {
                        self.b.emit_res(self.cur, op::LOGICAL_NOT, bool_ty, &[a])
                    }
                    (Bool::FALSE, h) => {
                        let h = self.eval_bool(h);
                        self.b.emit_res(self.cur, op::LOGICAL_AND, bool_ty, &[a, h])
                    }
                    (l, Bool::TRUE) => {
                        let l = self.eval_bool(l);
                        self.b.emit_res(self.cur, op::LOGICAL_OR, bool_ty, &[a, l])
                    }
                    (l, h) => {
                        let t = self.eval_bool(h);
                        let f = self.eval_bool(l);
                        self.b.emit_res(self.cur, op::SELECT, bool_ty, &[a, t, f])
                    }
                }
            }
        };
        self.bools.insert((self.cur, false, cond), res);
        res
    }

    fn eval_atom(&mut self, atom: Atom) -> SpvId {
        match atom {
            Atom::Lane(v) => self
                .lane_bits
                .get(&v)
                .copied()
                .or_else(|| self.bool_of(v).ok())
                .unwrap_or_else(|| self.b.const_bool(false)),
            Atom::Uniform(v) => self.bool_of(v).unwrap_or_else(|_| self.b.const_bool(false)),
            Atom::Phi(v) => self
                .mask_phis
                .get(&v)
                .copied()
                .or_else(|| self.lane_bits.get(&v).copied())
                .unwrap_or_else(|| self.b.const_bool(false)),
            Atom::QuadLive(_) => lower_wave::lower_quad_live(self, self.cur),
            Atom::Quad(v) => {
                let bit = self
                    .lane_bits
                    .get(&v)
                    .copied()
                    .or_else(|| self.bool_of(v).ok())
                    .unwrap_or_else(|| self.b.const_bool(true));
                self.b.require_cap(cap::GROUP_NON_UNIFORM);
                self.b.require_cap(cap::GROUP_NON_UNIFORM_QUAD);
                let bool_ty = self.b.ty_bool();
                let sg = self.b.const_u32(scope::SUBGROUP);
                let lane0 = self.b.const_u32(0);
                let mut acc = self.b.emit_res(
                    self.cur,
                    op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    bool_ty,
                    &[sg, bit, lane0],
                );
                for lane in 1..4u32 {
                    let lane_c = self.b.const_u32(lane);
                    let q = self.b.emit_res(
                        self.cur,
                        op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
                        bool_ty,
                        &[sg, bit, lane_c],
                    );
                    acc = self
                        .b
                        .emit_res(self.cur, op::LOGICAL_OR, bool_ty, &[acc, q]);
                }
                acc
            }
            Atom::Opaque(lo, hi) => {
                let lane = self.subgroup_lane_id();
                let u32_ty = self.b.ty_u32();
                let bool_ty = self.b.ty_bool();
                let lo_v = self.u32_of(lo).unwrap_or_else(|_| self.b.const_u32(0));
                let word = if lo == hi {
                    lo_v
                } else {
                    let hi_v = self.u32_of(hi).unwrap_or_else(|_| self.b.const_u32(0));
                    let c32 = self.b.const_u32(32);
                    let is_hi =
                        self.b
                            .emit_res(self.cur, op::U_GREATER_THAN_EQUAL, bool_ty, &[lane, c32]);
                    self.b
                        .emit_res(self.cur, op::SELECT, u32_ty, &[is_hi, hi_v, lo_v])
                };
                let c31 = self.b.const_u32(31);
                let bit_idx = self
                    .b
                    .emit_res(self.cur, op::BITWISE_AND, u32_ty, &[lane, c31]);
                let shifted =
                    self.b
                        .emit_res(self.cur, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[word, bit_idx]);
                let one = self.b.const_u32(1);
                let masked = self
                    .b
                    .emit_res(self.cur, op::BITWISE_AND, u32_ty, &[shifted, one]);
                let zero = self.b.const_u32(0);
                self.b
                    .emit_res(self.cur, op::I_NOT_EQUAL, bool_ty, &[masked, zero])
            }
            Atom::Constant(mask) => {
                let lane = self.subgroup_lane_id();
                let u32_ty = self.b.ty_u32();
                let bool_ty = self.b.ty_bool();
                let lo_c = self.b.const_u32(mask as u32);
                let hi_c = self.b.const_u32((mask >> 32) as u32);
                let c32 = self.b.const_u32(32);
                let is_hi =
                    self.b
                        .emit_res(self.cur, op::U_GREATER_THAN_EQUAL, bool_ty, &[lane, c32]);
                let word = self
                    .b
                    .emit_res(self.cur, op::SELECT, u32_ty, &[is_hi, hi_c, lo_c]);
                let c31 = self.b.const_u32(31);
                let bit_idx = self
                    .b
                    .emit_res(self.cur, op::BITWISE_AND, u32_ty, &[lane, c31]);
                let shifted =
                    self.b
                        .emit_res(self.cur, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[word, bit_idx]);
                let one = self.b.const_u32(1);
                let masked = self
                    .b
                    .emit_res(self.cur, op::BITWISE_AND, u32_ty, &[shifted, one]);
                let zero = self.b.const_u32(0);
                self.b
                    .emit_res(self.cur, op::I_NOT_EQUAL, bool_ty, &[masked, zero])
            }
        }
    }

    pub fn subgroup_lane_id(&mut self) -> SpvId {
        if self.exchange.is_some() || self.mesh_info.is_some() {
            return lower_wave::console_lane_in(self, self.cur);
        }
        if let Some(clane) = self.clane {
            return clane;
        }
        self.b.require_cap(cap::GROUP_NON_UNIFORM);
        let u32_ty = self.b.ty_u32();
        let var = self.builtin_var(
            storage::INPUT,
            builtin::SUBGROUP_LOCAL_INVOCATION_ID,
            u32_ty,
        );
        self.b.emit_res(self.cur, op::LOAD, u32_ty, &[var])
    }

    pub fn builtin_var(&mut self, storage_class: u32, builtin_id: u32, val_ty: SpvId) -> SpvId {
        if let Some(&id) = self.builtin_vars.get(&(storage_class, builtin_id)) {
            return id;
        }
        let ptr_ty = self.b.ty_ptr(storage_class, val_ty);
        let var = self.b.add_global_var(ptr_ty, storage_class);
        self.b.decorate(var, dec::BUILTIN, &[builtin_id]);
        if self.native.stage == HwStage::Ps
            && storage_class == storage::INPUT
            && builtin_id == builtin::SUBGROUP_LOCAL_INVOCATION_ID
        {
            self.b.decorate(var, dec::FLAT, &[]);
        }
        self.builtin_vars.insert((storage_class, builtin_id), var);
        var
    }

    pub fn begin_guarded(&mut self, guard: SpvId) -> (BlockId, BlockId) {
        if self.in_guard == 0 {
            self.pre_guard_block = Some(self.cur);
        }
        self.in_guard += 1;
        let then_blk = self.b.new_block();
        let merge_blk = self.b.new_block();
        self.b
            .terminate_selection(self.cur, guard, then_blk, merge_blk, merge_blk);
        self.cur = then_blk;
        (then_blk, merge_blk)
    }

    pub fn end_guarded(&mut self, merge: BlockId) {
        if !self.b.block_is_terminated(self.cur) {
            self.b.terminate_branch(self.cur, merge);
        }
        self.cur = merge;
        self.in_guard = self.in_guard.saturating_sub(1);
        if self.in_guard == 0 {
            self.pre_guard_block = None;
        }
    }

    pub fn ensure_pc_var(&mut self) -> SpvId {
        if let Some(v) = self.pc_var {
            return v;
        }
        let u32_ty = self.b.ty_u32();
        let arr_ty = self
            .b
            .ty(TypeKey::ArrayStrided(u32_ty, PUSH_CONSTANTS_SIZE / 4, 4));
        let st_ty = self.b.ty(TypeKey::Struct {
            fields: vec![arr_ty],
            block: true,
            offsets: vec![0],
        });
        let ptr_ty = self.b.ty_ptr(storage::PUSH_CONSTANT, st_ty);
        let var = self.b.add_global_var(ptr_ty, storage::PUSH_CONSTANT);
        self.pc_var = Some(var);
        var
    }

    pub fn load_pc_u32(&mut self, block: BlockId, dword_idx: u32) -> SpvId {
        let pc = self.ensure_pc_var();
        let u32_ty = self.b.ty_u32();
        let ptr_u32 = self.b.ty_ptr(storage::PUSH_CONSTANT, u32_ty);
        let c0 = self.b.const_u32(0);
        let ci = self.b.const_u32(dword_idx);
        let ptr = self
            .b
            .emit_res(block, op::ACCESS_CHAIN, ptr_u32, &[pc, c0, ci]);
        self.b.emit_res(block, op::LOAD, u32_ty, &[ptr])
    }

    pub fn load_pc_u64(&mut self, block: BlockId, byte_offset: u32) -> SpvId {
        let lo = self.load_pc_u32(block, byte_offset / 4);
        let hi = self.load_pc_u32(block, byte_offset / 4 + 1);
        let u64_ty = self.b.ty_u64();
        let lo64 = self.b.emit_res(block, op::U_CONVERT, u64_ty, &[lo]);
        let hi64 = self.b.emit_res(block, op::U_CONVERT, u64_ty, &[hi]);
        let c32 = self.b.const_u64(32);
        let hi_sh = self
            .b
            .emit_res(block, op::SHIFT_LEFT_LOGICAL, u64_ty, &[hi64, c32]);
        self.b
            .emit_res(block, op::BITWISE_OR, u64_ty, &[lo64, hi_sh])
    }

    fn inline_ud_limit(&self) -> (u32, u32) {
        match self.native.stage {
            HwStage::Cs => (INLINE_USER_DATA_CS, PC_OFF_CS_UD),
            HwStage::Ps => (INLINE_USER_DATA_GFX, PC_OFF_PS_UD),
            _ => (INLINE_USER_DATA_GFX, PC_OFF_STAGE0_UD),
        }
    }

    pub fn user_word(&mut self, index: u32, slot: u8, root: RootType, dword: u32) -> SpvId {
        self.user_reads.entry(index).or_insert(UserData {
            index,
            slot,
            root,
            dword,
        });
        let (limit, pc_base) = self.inline_ud_limit();
        if index < limit && !self.uses_bda_user_data {
            return self.load_pc_u32(self.cur, pc_base / 4 + index);
        }
        self.uses_bda_user_data = true;
        let (addr, size) = self.bda_root_header(ROOT_OFF_USER_DATA);
        let off = self.b.const_u32(index * 4);
        self.load_bda_u32_checked(addr, size, off, true)
    }

    pub fn host_word(&mut self, root: RootType, slot: u8, dword: u32) -> SpvId {
        if let Some(&idx) = self
            .user_reads
            .iter()
            .find(|(_, u)| u.root == root && u.slot == slot && u.dword == dword)
            .map(|(i, _)| i)
        {
            return self.user_word(idx, slot, root, dword);
        }
        let base = self
            .native
            .layout
            .iter()
            .map(|rp| u32::from(rp.user_data) + rp.sgprs)
            .max()
            .unwrap_or(0)
            .saturating_sub(self.user_first);
        let next = self
            .user_reads
            .keys()
            .next_back()
            .map_or(base, |&k| (k + 1).max(base));
        self.user_word(next, slot, root, dword)
    }

    fn ensure_globals_bda(&mut self) -> SpvId {
        self.uses_globals_table = true;
        if let Some(id) = self.globals_bda {
            return id;
        }
        let id = self.load_pc_u64(self.entry, PC_OFF_GLOBALS_BDA);
        self.globals_bda = Some(id);
        id
    }

    fn ensure_root_bda(&mut self) -> SpvId {
        if let Some(id) = self.root_bda {
            return id;
        }
        let off = match self.native.stage {
            HwStage::Ps => PC_OFF_PS_ROOT_BDA,
            _ => PC_OFF_STAGE0_ROOT_BDA,
        };
        let id = self.load_pc_u64(self.entry, off);
        self.root_bda = Some(id);
        id
    }

    fn load_bda_desc_at(
        &mut self,
        block: BlockId,
        base_u64: SpvId,
        byte_offset: u32,
    ) -> (SpvId, SpvId) {
        let u64_ty = self.b.ty_u64();
        let u32_ty = self.b.ty_u32();
        let addr_va = if byte_offset == 0 {
            base_u64
        } else {
            let off_c = self.b.const_u64(u64::from(byte_offset));
            self.b
                .emit_res(block, op::I_ADD, u64_ty, &[base_u64, off_c])
        };
        let size_va_off = self.b.const_u64(u64::from(byte_offset + 8));
        let size_va = self
            .b
            .emit_res(block, op::I_ADD, u64_ty, &[base_u64, size_va_off]);
        let ptr_u64 = self.b.ty_psb_ptr(u64_ty, true);
        let ptr_u32 = self.b.ty_psb_ptr(u32_ty, true);
        let p_addr = self
            .b
            .emit_res(block, op::CONVERT_U_TO_PTR, ptr_u64, &[addr_va]);
        let p_size = self
            .b
            .emit_res(block, op::CONVERT_U_TO_PTR, ptr_u32, &[size_va]);
        let addr = self
            .b
            .emit_res(block, op::LOAD, u64_ty, &[p_addr, mem_op::ALIGNED, 8]);
        let size = self
            .b
            .emit_res(block, op::LOAD, u32_ty, &[p_size, mem_op::ALIGNED, 4]);
        (addr, size)
    }

    pub fn bda_global(&mut self, global_byte_offset: u32) -> (SpvId, SpvId) {
        if let Some(&pair) = self.bda_desc_cache.get(&(0, global_byte_offset)) {
            return pair;
        }
        let base = self.ensure_globals_bda();
        let pair = self.load_bda_desc_at(self.entry, base, global_byte_offset);
        self.bda_desc_cache.insert((0, global_byte_offset), pair);
        pair
    }

    pub fn bda_root_header(&mut self, header_byte_offset: u32) -> (SpvId, SpvId) {
        if let Some(&pair) = self.bda_desc_cache.get(&(1, header_byte_offset)) {
            return pair;
        }
        let base = self.ensure_root_bda();
        let pair = self.load_bda_desc_at(self.entry, base, header_byte_offset);
        self.bda_desc_cache.insert((1, header_byte_offset), pair);
        pair
    }

    pub fn bda_root(&mut self, kind: RootDescKind, slot: u8) -> (SpvId, SpvId) {
        let binding = RootBinding { kind, slot };
        let idx = match self.root_bindings.iter().position(|&b| b == binding) {
            Some(i) => i,
            None => {
                self.root_bindings.push(binding);
                match kind {
                    RootDescKind::Cbv if !self.root_cbvs.contains(&slot) => {
                        self.root_cbvs.push(slot);
                    }
                    RootDescKind::Srv if !self.root_srvs.contains(&slot) => {
                        self.root_srvs.push(slot);
                    }
                    RootDescKind::Uav if !self.root_uavs.contains(&slot) => {
                        self.root_uavs.push(slot);
                    }
                    _ => {}
                }
                self.root_bindings.len() - 1
            }
        };
        self.bda_root_header(ROOT_OFF_DESCS + (idx as u32) * BDA_BUFFER_SIZE)
    }

    fn load_global_u64_at_entry(&mut self, byte_offset: u32) -> SpvId {
        let base = self.ensure_globals_bda();
        let u64_ty = self.b.ty_u64();
        let off_c = self.b.const_u64(u64::from(byte_offset));
        let va = self
            .b
            .emit_res(self.entry, op::I_ADD, u64_ty, &[base, off_c]);
        let ptr_u64 = self.b.ty_psb_ptr(u64_ty, true);
        let p = self
            .b
            .emit_res(self.entry, op::CONVERT_U_TO_PTR, ptr_u64, &[va]);
        self.b
            .emit_res(self.entry, op::LOAD, u64_ty, &[p, mem_op::ALIGNED, 8])
    }

    pub fn ensure_zero_va(&mut self) -> SpvId {
        if let Some(id) = self.zero_va {
            return id;
        }
        let id = self.load_global_u64_at_entry(GLOBAL_OFF_ZERO_VA);
        self.zero_va = Some(id);
        id
    }

    pub fn ensure_sink_va(&mut self) -> SpvId {
        if let Some(id) = self.sink_va {
            return id;
        }
        let id = self.load_global_u64_at_entry(GLOBAL_OFF_SINK_VA);
        self.sink_va = Some(id);
        id
    }

    pub fn load_bda_u32_checked(
        &mut self,
        addr: SpvId,
        size_bytes: SpvId,
        byte_off: SpvId,
        read_only: bool,
    ) -> SpvId {
        let zero_va = self.ensure_zero_va();
        self.b
            .call_bda_load_u32(self.cur, addr, size_bytes, byte_off, zero_va, read_only)
    }

    pub fn store_bda_u32_checked(
        &mut self,
        addr: SpvId,
        size_bytes: SpvId,
        byte_off: SpvId,
        val: SpvId,
    ) {
        let sink_va = self.ensure_sink_va();
        self.b
            .call_bda_store_u32(self.cur, addr, size_bytes, byte_off, val, sink_va);
    }

    pub fn load_bda_vec_checked(
        &mut self,
        addr: SpvId,
        size_bytes: SpvId,
        byte_off: SpvId,
        read_only: bool,
        count: u32,
    ) -> SpvId {
        let zero_va = self.ensure_zero_va();
        self.b.call_bda_load_vec(
            self.cur, addr, size_bytes, byte_off, zero_va, read_only, count,
        )
    }

    pub fn store_bda_vec_checked(
        &mut self,
        addr: SpvId,
        size_bytes: SpvId,
        byte_off: SpvId,
        val_vec: SpvId,
        count: u32,
    ) {
        let sink_va = self.ensure_sink_va();
        self.b.call_bda_store_vec(
            self.cur, addr, size_bytes, byte_off, val_vec, sink_va, count,
        );
    }

    pub fn set0_var(
        &mut self,
        binding: u32,
        elem_ty: SpvId,
        storage_class: u32,
        non_writable: bool,
    ) -> SpvId {
        let key = (binding, elem_ty, non_writable);
        if let Some(&id) = self.set0_vars.get(&key) {
            return id;
        }
        self.b.require_cap(cap::RUNTIME_DESCRIPTOR_ARRAY);
        let arr_ty = self.b.ty(TypeKey::RuntimeArray {
            elem: elem_ty,
            stride: None,
        });
        let ptr_ty = self.b.ty_ptr(storage_class, arr_ty);
        let var = self.b.add_global_var(ptr_ty, storage_class);
        self.b.decorate(var, dec::DESCRIPTOR_SET, &[SET_BINDLESS]);
        self.b.decorate(var, dec::BINDING, &[binding]);
        if non_writable {
            self.b.decorate(var, dec::NON_WRITABLE, &[]);
        }
        self.set0_vars.insert(key, var);
        var
    }

    pub fn static_sampler_var(&mut self, index: u32) -> SpvId {
        if let Some(&id) = self.static_sampler_vars.get(&index) {
            return id;
        }
        let samp_ty = self.b.ty(TypeKey::Sampler);
        let ptr_ty = self.b.ty_ptr(storage::UNIFORM_CONSTANT, samp_ty);
        let var = self.b.add_global_var(ptr_ty, storage::UNIFORM_CONSTANT);
        let set = if self.native.stage == HwStage::Ps {
            SET_SAMPLERS_PS
        } else {
            SET_SAMPLERS_STAGE0
        };
        self.b.decorate(var, dec::DESCRIPTOR_SET, &[set]);
        self.b.decorate(var, dec::BINDING, &[index]);
        self.static_sampler_vars.insert(index, var);
        var
    }

    pub fn add_sampler(&mut self, words: [u32; 4], is_cmp: bool) -> u32 {
        let idx = match self.samplers.iter().position(|&w| w == words) {
            Some(i) => i as u32,
            None => {
                self.samplers.push(words);
                (self.samplers.len() - 1) as u32
            }
        };
        if is_cmp && idx < 64 {
            self.cmp_samplers |= 1u64 << idx;
        }
        idx
    }

    pub fn lds_var(&mut self) -> SpvId {
        if let Some(id) = self.lds_var_id {
            return id;
        }
        let len = self.lds_dwords.max(1);
        let u32_ty = self.b.ty_u32();
        let arr_ty = self.b.ty(TypeKey::Array(u32_ty, len));
        let ptr_ty = self.b.ty_ptr(storage::WORKGROUP, arr_ty);
        let var = self.b.add_global_var(ptr_ty, storage::WORKGROUP);
        self.lds_var_id = Some(var);
        var
    }

    pub fn group_barrier(&mut self, block: BlockId, include_uav: bool) {
        self.group_barrier_scoped(block, include_uav, false);
    }

    pub fn group_barrier_scoped(
        &mut self,
        block: BlockId,
        include_uav: bool,
        device_scope: bool,
    ) {
        let exec_scope = self.b.const_u32(scope::WORKGROUP);
        let mem_scope = self.b.const_u32(if device_scope {
            scope::DEVICE
        } else {
            scope::WORKGROUP
        });
        let mut sem = mem_sem::ACQUIRE_RELEASE | mem_sem::WORKGROUP_MEMORY;
        if include_uav || device_scope {
            sem |= mem_sem::UNIFORM_MEMORY | mem_sem::IMAGE_MEMORY;
        }
        let sem_id = self.b.const_u32(sem);
        self.b
            .emit(block, op::CONTROL_BARRIER, &[exec_scope, mem_scope, sem_id]);
    }

    pub fn flat_group(&self) -> bool {
        match (self.threads, self.wave_size, self.mesh_info) {
            (Some(t), Some(wave), None) => {
                wave != 0 && t[0] % wave != 0 && t.iter().product::<u32>() % wave == 0
            }
            _ => false,
        }
    }

    pub fn host_threads(&self) -> Option<[u32; 3]> {
        let t = self.threads?;
        Some(if self.flat_group() {
            [t.iter().product(), 1, 1]
        } else {
            t
        })
    }

    pub fn inline_const(&mut self, c: u8) -> Option<SpvId> {
        let bits = crate::resource::inline(c)?;
        Some(self.b.const_u32(bits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_spirv_val(words: &[u32]) {
        let path = std::path::Path::new("/usr/bin/spirv-val");
        if !path.exists() {
            return;
        }
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let mut child = std::process::Command::new(path)
            .args(["--target-env", "vulkan1.3"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn spirv-val");
        {
            use std::io::Write;
            child
                .stdin
                .as_mut()
                .expect("stdin")
                .write_all(&bytes)
                .expect("write spirv");
        }
        let out = child.wait_with_output().expect("wait spirv-val");
        assert!(
            out.status.success(),
            "spirv-val failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn minimal_osg1_dxbc() -> Vec<u8> {
        let mut osg1 = Vec::new();
        osg1.extend_from_slice(&1u32.to_le_bytes());
        osg1.extend_from_slice(&8u32.to_le_bytes());
        osg1.extend_from_slice(&0u32.to_le_bytes());
        osg1.extend_from_slice(&40u32.to_le_bytes());
        osg1.extend_from_slice(&0u32.to_le_bytes());
        osg1.extend_from_slice(&1u32.to_le_bytes());
        osg1.extend_from_slice(&3u32.to_le_bytes());
        osg1.extend_from_slice(&0u32.to_le_bytes());
        osg1.extend_from_slice(&[0x0Fu8, 0x0Fu8, 0, 0]);
        osg1.extend_from_slice(&0u32.to_le_bytes());
        osg1.extend_from_slice(b"SV_Position\0");

        let mut dxbc = Vec::new();
        dxbc.extend_from_slice(b"DXBC");
        dxbc.extend_from_slice(&[0u8; 16]);
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        let part_off = 36u32;
        let total = part_off + 8 + osg1.len() as u32;
        dxbc.extend_from_slice(&total.to_le_bytes());
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&part_off.to_le_bytes());
        dxbc.extend_from_slice(b"OSG1");
        dxbc.extend_from_slice(&(osg1.len() as u32).to_le_bytes());
        dxbc.extend_from_slice(&osg1);
        dxbc
    }

    #[test]
    fn quad_mask_ps_spirv_passes_spirv_val() {
        let dxbc = minimal_osg1_dxbc();
        let shader = quad_mask_ps_spirv(&dxbc).expect("quad_mask_ps_spirv");
        assert_eq!(shader.stage, HwStage::Ps);
        assert_eq!(shader.user_data.len(), 1);
        validate_spirv(&shader.spirv).expect("self-validate quad_mask_ps_spirv");
        run_spirv_val(&shader.spirv);
    }

    #[test]
    fn rect_list_gs_spirv_passes_spirv_val() {
        let outputs = vec![
            IoSemantic {
                name: "SV_Position".to_string(),
                index: 0,
                kind: 3,
                comp: 9,
                row: 0,
                col: 0,
                cols: 4,
                location: 0,
                component: 0,
                per_primitive: false,
                var_id: 0,
            },
            IoSemantic {
                name: "TEXCOORD".to_string(),
                index: 0,
                kind: 0,
                comp: 9,
                row: 1,
                col: 0,
                cols: 2,
                location: 1,
                component: 0,
                per_primitive: false,
                var_id: 0,
            },
        ];
        let spirv = rect_list_gs_spirv(&outputs).expect("rect_list_gs_spirv");
        validate_spirv(&spirv).expect("self-validate rect_list_gs_spirv");
        run_spirv_val(&spirv);
    }

    #[test]
    fn rect_list_gs_spirv_multi_attrs_passes_spirv_val() {
        let sem = |name: &str, index, kind, comp, row, col, cols| IoSemantic {
            name: name.to_string(),
            index,
            kind,
            comp,
            row,
            col,
            cols,
            location: row,
            component: col,
            per_primitive: false,
            var_id: 0,
        };
        let outputs = vec![
            sem("SV_Position", 0, 3, 9, 0, 0, 4),
            sem("COLOR", 0, 0, 9, 1, 0, 4),
            sem("TEXCOORD", 0, 0, 9, 2, 0, 2),
            sem("TEXCOORD", 1, 0, 5, 2, 2, 1),
            sem("TEXCOORD", 2, 0, 4, 3, 0, 2),
            sem("SV_ClipDistance", 0, 6, 9, 6, 0, 2),
            sem("SV_ClipDistance", 1, 6, 9, 7, 0, 1),
        ];
        let spirv = rect_list_gs_spirv(&outputs).expect("rect_list_gs_spirv multi-attr");
        validate_spirv(&spirv).expect("self-validate multi-attr rect_list_gs_spirv");
        run_spirv_val(&spirv);
        let with_layer = vec![
            sem("SV_Position", 0, 3, 9, 0, 0, 4),
            sem("SV_RenderTargetArrayIndex", 0, 4, 5, 1, 0, 1),
        ];
        assert!(rect_list_gs_spirv(&with_layer).is_err());
    }

    #[test]
    #[ignore]
    fn verify_real_gta_spirv() {
        let paths = [
            "/home/umceko/Downloads/torrents/GTA6.Xbox.v1.0.2.1-CYBERLEEK/XboxBvhBuilder.dll",
            "/home/umceko/Downloads/torrents/GTA6.Xbox.v1.0.2.1-CYBERLEEK/game_scarlett_master.exe",
        ];
        for path in paths {
            let Ok(data) = std::fs::read(path) else {
                continue;
            };
            let mut off = 0usize;
            let mut emitted = 0usize;
            let mut validated = 0usize;
            let mut failed_val = 0usize;
            let mut failed_tr = 0usize;
            while off + 32 <= data.len() {
                if &data[off..off + 4] == b"DXBC" {
                    let size = u32::from_le_bytes(data[off + 24..off + 28].try_into().unwrap())
                        as usize;
                    if size >= 32 && off + size <= data.len() {
                        let slice = &data[off..off + size];
                        if Container::parse(slice).is_ok() {
                            match translate_spirv(slice) {
                                Ok(sh) => {
                                    emitted += 1;
                                    let mut bytes = Vec::with_capacity(sh.spirv.len() * 4);
                                    for &w in &sh.spirv {
                                        bytes.extend_from_slice(&w.to_le_bytes());
                                    }
                                    let mut child = std::process::Command::new("/usr/bin/spirv-val")
                                        .args(["--target-env", "vulkan1.3"])
                                        .stdin(std::process::Stdio::piped())
                                        .stdout(std::process::Stdio::piped())
                                        .stderr(std::process::Stdio::piped())
                                        .spawn()
                                        .expect("spawn spirv-val");
                                    {
                                        use std::io::Write;
                                        child.stdin.as_mut().unwrap().write_all(&bytes).unwrap();
                                    }
                                    let out = child.wait_with_output().unwrap();
                                    if out.status.success() {
                                        validated += 1;
                                    } else {
                                        failed_val += 1;
                                        let err = String::from_utf8_lossy(&out.stderr);
                                        eprintln!("{path}@0x{off:x}: {err}");
                                        if failed_val == 1 {
                                            let _ = std::fs::write(
                                                "/projects/.hz-tmp/larp-vk/fail.spv",
                                                &bytes,
                                            );
                                        }
                                    }
                                }
                                Err(e) => {
                                    failed_tr += 1;
                                    eprintln!("{path}@0x{off:x}: translate err: {e}");
                                }
                            }
                            off += size;
                            continue;
                        }
                    }
                }
                off += 4;
            }
            eprintln!(
                "{path}: emitted={emitted} validated={validated} failed_val={failed_val} failed_tr={failed_tr}"
            );
            assert_eq!(failed_val, 0, "{path} had spirv-val failures");
        }
    }

    #[test]
    fn structured_cfg_handles_multi_exit_loop_and_overlapping_dag() {
        let exits = vec![
            crate::structure::LaneExit::Branch {
                when: Bool::TRUE,
                taken: 1,
                not_taken: 6,
            },
            crate::structure::LaneExit::Branch {
                when: Bool::TRUE,
                taken: 2,
                not_taken: 4,
            },
            crate::structure::LaneExit::Branch {
                when: Bool::TRUE,
                taken: 5,
                not_taken: 3,
            },
            crate::structure::LaneExit::Jump(1),
            crate::structure::LaneExit::Branch {
                when: Bool::TRUE,
                taken: 6,
                not_taken: 5,
            },
            crate::structure::LaneExit::Jump(6),
            crate::structure::LaneExit::End,
        ];
        let mut b = SpvBuilder::new(exec_model::GL_COMPUTE);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[1, 1, 1]);
        let entry = b.new_block();
        let cfg = lower_cfg::analyze_exits(&exits, &mut b);
        assert!(
            cfg.dispatch.is_none(),
            "reducible multi-exit loop must not use dispatch fallback"
        );
        b.terminate_branch(entry, cfg.ir_block(0).expect("entry ir block"));
        let cond = b.const_bool(true);
        let c0 = b.const_u32(0);
        for (&h, lp) in &cfg.loops {
            let hdr = cfg.ir_block(h).expect("loop hdr");
            let body = b.new_block();
            b.emit(entry, op::STORE, &[lp.counter_var, c0]);
            b.terminate_loop_branch(hdr, lp.merge_block, lp.latch_block, None, Some(body));
            if let Some(sel) = cfg.selection_merges.get(&h) {
                let t = b.new_block();
                if let Some((v, code)) = sel.true_edge.set_var {
                    let cc = b.const_u32(code);
                    b.emit(t, op::STORE, &[v, cc]);
                }
                b.terminate_branch(t, sel.true_edge.target);
                let f = b.new_block();
                if let Some((v, code)) = sel.false_edge.set_var {
                    let cc = b.const_u32(code);
                    b.emit(f, op::STORE, &[v, cc]);
                }
                b.terminate_branch(f, sel.false_edge.target);
                b.terminate_selection(body, cond, t, f, sel.merge_block);
            }
        }
        for &u in &cfg.rpo_order {
            if cfg.loops.contains_key(&u) {
                continue;
            }
            let blk = cfg.ir_block(u).expect("ir blk");
            match exits[u] {
                crate::structure::LaneExit::End => b.terminate_return(blk),
                crate::structure::LaneExit::Jump(_) => {
                    let step = cfg.jump_edges[&u];
                    if let Some((v, code)) = step.set_var {
                        let cc = b.const_u32(code);
                        b.emit(blk, op::STORE, &[v, cc]);
                    }
                    b.terminate_branch(blk, step.target);
                }
                crate::structure::LaneExit::Branch { .. } => {
                    let sel = cfg.selection_merges[&u];
                    let t = b.new_block();
                    if let Some((v, code)) = sel.true_edge.set_var {
                        let cc = b.const_u32(code);
                        b.emit(t, op::STORE, &[v, cc]);
                    }
                    b.terminate_branch(t, sel.true_edge.target);
                    let f = b.new_block();
                    if let Some((v, code)) = sel.false_edge.set_var {
                        let cc = b.const_u32(code);
                        b.emit(f, op::STORE, &[v, cc]);
                    }
                    b.terminate_branch(f, sel.false_edge.target);
                    b.terminate_selection(blk, cond, t, f, sel.merge_block);
                }
                crate::structure::LaneExit::Indirect => unreachable!(),
            }
        }
        let rpo = lower_cfg::linearize_rpo(&b, entry);
        b.demote_non_dominated_ssa(&rpo);
        let (words, _) = b.finish(&rpo);
        validate_spirv(&words).expect("self-validate structured multi-exit loop");
        run_spirv_val(&words);
    }

    #[test]
    fn emit_res_front_orders_load_before_self_loop_store() {
        let mut b = SpvBuilder::new(exec_model::GL_COMPUTE);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[1, 1, 1]);
        let u32_ty = b.ty_u32();
        let ptr_ty = b.ty_ptr(storage::FUNCTION, u32_ty);
        let var = b.add_local_var(ptr_ty);
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let entry = b.new_block();
        let body = b.new_block();
        b.emit(entry, op::STORE, &[var, c0]);
        b.terminate_branch(entry, body);
        b.emit(body, op::STORE, &[var, c1]);
        let loaded = b.emit_res_front(body, op::LOAD, u32_ty, &[var]);
        let _sum = b.emit_res(body, op::I_ADD, u32_ty, &[loaded, c1]);
        b.terminate_return(body);
        let rpo = lower_cfg::linearize_rpo(&b, entry);
        let (words, _) = b.finish(&rpo);
        validate_spirv(&words).expect("self-validate emit_res_front");
        run_spirv_val(&words);
    }

    #[test]
    fn mesh_stage_user_sgpr_and_exports_pass_spirv_val() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0x7e00_0208,
            0xbefc_03ff,
            (1u32 << 12) | 3,
            0xbf90_0009,
            0xf800_08cf,
            0x0000_0000,
            0xf800_0141,
            0x0000_0000,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 4,
            layout: vec![crate::RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: Vec::new(),
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: Vec::new(),
                clip_cntl: 0,
                threads: 32,
                max_vertices: 3,
                max_primitives: 1,
                topology: 2,
                lds_bytes: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build mesh ir");
        let shader = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate mesh shader");
        assert_eq!(shader.stage, HwStage::Ms);
        assert!(
            shader
                .user_data
                .iter()
                .any(|u| u.index == 0 && u.slot == 0 && u.root == RootType::Constants),
            "expected root constant user_data entry for s8 (user_data 0 + 8)"
        );
        validate_spirv(&shader.spirv).expect("self-validate mesh spirv");
        run_spirv_val(&shader.spirv);
    }

    #[test]
    fn spirv_constants_min_lod_and_derivatives() {
        assert_eq!(cap::MIN_LOD, 42);
        assert_eq!(op::FWIDTH_FINE, 212);
        assert_eq!(op::DPDX_COARSE, 213);
        assert_eq!(op::DPDY_COARSE, 214);
    }

    #[test]
    fn mesh_clip_distance_param_export_passes_spirv_val() {
        let mut osg1 = Vec::new();
        let names_off = 8u32 + 3 * 32;
        let name_pos = names_off;
        let name_clip = name_pos + 12;
        osg1.extend_from_slice(&3u32.to_le_bytes());
        osg1.extend_from_slice(&8u32.to_le_bytes());
        let push_el = |buf: &mut Vec<u8>, name_off: u32, sem_idx: u32, kind: u32, reg: u32, mask: u8| {
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&name_off.to_le_bytes());
            buf.extend_from_slice(&sem_idx.to_le_bytes());
            buf.extend_from_slice(&kind.to_le_bytes());
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&reg.to_le_bytes());
            buf.extend_from_slice(&[mask, mask, 0, 0]);
            buf.extend_from_slice(&0u32.to_le_bytes());
        };
        push_el(&mut osg1, name_pos, 0, 1, 0, 0x0f);
        push_el(&mut osg1, name_clip, 0, 2, 1, 0x01);
        push_el(&mut osg1, name_clip, 1, 2, 2, 0x01);
        osg1.extend_from_slice(b"SV_Position\0");
        osg1.extend_from_slice(b"SV_ClipDistance\0");

        let mut dxbc = Vec::new();
        dxbc.extend_from_slice(b"DXBC");
        dxbc.extend_from_slice(&[0u8; 16]);
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        let part_off = 36u32;
        let total = part_off + 8 + osg1.len() as u32;
        dxbc.extend_from_slice(&total.to_le_bytes());
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&part_off.to_le_bytes());
        dxbc.extend_from_slice(b"OSG1");
        dxbc.extend_from_slice(&(osg1.len() as u32).to_le_bytes());
        dxbc.extend_from_slice(&osg1);

        let c = Container::parse(&dxbc).expect("parse clip dxbc");
        let words: &[u32] = &[
            0xbefc_03ff,
            (1u32 << 12) | 3,
            0xbf90_0009,
            0xf800_08cf,
            0x0000_0000,
            0xf800_0211,
            0x0000_0000,
            0xf800_0221,
            0x0000_0000,
            0xf800_0141,
            0x0000_0000,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: vec![
                    crate::native::VsOutput {
                        param: 1,
                        usage: crate::native::Usage::ClipDistance,
                        row: 1,
                        fp16: false,
                        pack2: false,
                    },
                    crate::native::VsOutput {
                        param: 2,
                        usage: crate::native::Usage::ClipDistance,
                        row: 2,
                        fp16: false,
                        pack2: false,
                    },
                ],
                clip_cntl: 0,
                threads: 32,
                max_vertices: 3,
                max_primitives: 1,
                topology: 2,
                lds_bytes: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build mesh clip ir");
        let shader = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate mesh clip shader");
        validate_spirv(&shader.spirv).expect("self-validate mesh clip spirv");
        run_spirv_val(&shader.spirv);
    }

    #[test]
    fn fragment_subgroup_lane_id_is_decorated_flat() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xd765_0000,
            193 | (128 << 9),
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 0,
                db_shader_control: 0,
                patches: Vec::new(),
            },
            code,
        };
        let p = crate::spill::build(&native).expect("build ps ir");
        let shader = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate ps shader");
        let mut lane_var = None;
        let mut has_flat = false;
        let mut i = 5usize;
        while i < shader.spirv.len() {
            let wc = (shader.spirv[i] >> 16) as usize;
            let opc = (shader.spirv[i] & 0xffff) as u16;
            if opc == op::DECORATE && wc >= 4 && shader.spirv[i + 2] == dec::BUILTIN
                && shader.spirv[i + 3] == builtin::SUBGROUP_LOCAL_INVOCATION_ID
            {
                lane_var = Some(shader.spirv[i + 1]);
            }
            i += wc;
        }
        let lane_var = lane_var.expect("SubgroupLocalInvocationId builtin var");
        i = 5;
        while i < shader.spirv.len() {
            let wc = (shader.spirv[i] >> 16) as usize;
            let opc = (shader.spirv[i] & 0xffff) as u16;
            if opc == op::DECORATE
                && wc >= 3
                && shader.spirv[i + 1] == lane_var
                && shader.spirv[i + 2] == dec::FLAT
            {
                has_flat = true;
            }
            i += wc;
        }
        assert!(has_flat, "SubgroupLocalInvocationId must have Flat in PS");
        validate_spirv(&shader.spirv).expect("self-validate ps flat spirv");
        run_spirv_val(&shader.spirv);
    }

    #[test]
    fn bfe_and_v_mad_i64_i32_pass_spirv_val() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xd765_0000,
            193 | (128 << 9),
            0x8000_0000 | (0x27 << 23),
            0xd548_0000,
            256 | (128 << 9) | (132 << 18),
            0xd577_6a00,
            256 | (256 << 9) | (256 << 18),
            0xbf87_0001,
            0xbf8a_0000,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [64, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build cs ir");
        let shader = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate cs bfe/mad_i64");
        let mut has_s_lt = false;
        let mut i = 5usize;
        while i < shader.spirv.len() {
            let wc = (shader.spirv[i] >> 16) as usize;
            let opc = (shader.spirv[i] & 0xffff) as u16;
            if opc == op::S_LESS_THAN {
                has_s_lt = true;
            }
            i += wc;
        }
        assert!(has_s_lt, "v_mad_i64_i32 should emit signed overflow check");
        validate_spirv(&shader.spirv).expect("self-validate bfe/mad_i64 spirv");
        run_spirv_val(&shader.spirv);
    }

    #[test]
    fn eval_bool_respects_bdd_polarity_and_compound_predicates() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let run_branch = |cbranch_word: u32| -> Vec<u32> {
            let words: &[u32] = &[
                0xbf06_8000,
                cbranch_word,
                0xbe81_0381,
                0xbf81_0000,
            ];
            let mut code = Vec::with_capacity(words.len() * 4);
            for &w in words {
                code.extend_from_slice(&w.to_le_bytes());
            }
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 4,
                layout: vec![crate::native::RootParam {
                    root: RootType::Constants,
                    slot: 0,
                    user_data: 0,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                }],
                used: Vec::new(),
                io: StageIo::Cs(crate::native::ComputeIo {
                    threads: [32, 1, 1],
                    rsrc2: 0,
                }),
                code,
            };
            let p = crate::spill::build(&native).expect("build branch ir");
            let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
                .expect("translate branch shader");
            validate_spirv(&sh.spirv).expect("self-validate branch spirv");
            run_spirv_val(&sh.spirv);
            sh.spirv
        };

        let count_op = |spv: &[u32], target: u16| -> usize {
            let mut n = 0;
            let mut i = 5usize;
            while i < spv.len() {
                let wc = (spv[i] >> 16) as usize;
                let opc = (spv[i] & 0xffff) as u16;
                if opc == target {
                    n += 1;
                }
                i += wc;
            }
            n
        };

        let scc1_spv = run_branch(0xbf85_0001);
        let scc0_spv = run_branch(0xbf84_0001);
        assert_eq!(count_op(&scc1_spv, op::LOGICAL_NOT), 0);
        assert_eq!(count_op(&scc0_spv, op::LOGICAL_NOT), 1);

        let compound_words: &[u32] = &[
            0xd765_0000,
            193 | (128 << 9),
            0x7d04_0080,
            0xbe82_036a,
            0x7d04_0081,
            0x876a_6a02,
            0xbf87_0001,
            0xbf8a_0000,
            0xbf81_0000,
        ];
        let mut compound_code = Vec::with_capacity(compound_words.len() * 4);
        for &w in compound_words {
            compound_code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [32, 1, 1],
                rsrc2: 0,
            }),
            code: compound_code,
        };
        let p = crate::spill::build(&native).expect("build compound ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate compound bdd shader");
        assert!(count_op(&sh.spirv, op::LOGICAL_AND) >= 1);
        assert_eq!(count_op(&sh.spirv, op::LOGICAL_NOT), 0);
        validate_spirv(&sh.spirv).expect("self-validate compound bdd spirv");
        run_spirv_val(&sh.spirv);
    }

    #[test]
    fn ray_valid_rejects_inf_and_nan() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [32, 1, 1],
                rsrc2: 0,
            }),
            code: 0xbf81_0000u32.to_le_bytes().to_vec(),
        };
        let p = crate::spill::build(&native).expect("build ir");
        let st = crate::structure::structure(&p).expect("structure");
        let io = crate::io::raise(&p, &native).expect("io");
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).expect("res");
        let mut ctx = LowerCtx::new(
            &native,
            &p,
            &st,
            &io,
            &res,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
            SpirvOptions::default(),
            by_hash::rules(&c),
        );
        ctx.b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        ctx.set_cur(ctx.entry);
        let z = ctx.b.const_f32(0);
        let one = ctx.b.const_f32(1.0f32.to_bits());
        let o0 = ctx.b.const_f32(2.0f32.to_bits());
        let o1 = ctx.b.const_f32(3.0f32.to_bits());
        let o2 = ctx.b.const_f32(4.0f32.to_bits());
        let d0 = ctx.b.const_f32(5.0f32.to_bits());
        let d1 = ctx.b.const_f32(6.0f32.to_bits());
        let d2 = ctx.b.const_f32(7.0f32.to_bits());
        let valid = lower_rt::ray_valid(&mut ctx, z, one, [o0, o1, o2], [d0, d1, d2]);
        let then_blk = ctx.b.new_block();
        let merge_blk = ctx.b.new_block();
        ctx.b
            .terminate_selection(ctx.cur, valid, then_blk, merge_blk, merge_blk);
        ctx.b.terminate_branch(then_blk, merge_blk);
        ctx.b.terminate_return(merge_blk);
        let (spv, _) = ctx.b.finish(&[ctx.entry, then_blk, merge_blk]);
        let mut nans = 0usize;
        let mut infs = 0usize;
        let mut i = 5usize;
        while i < spv.len() {
            let wc = (spv[i] >> 16) as usize;
            let opc = (spv[i] & 0xffff) as u16;
            if opc == op::IS_NAN {
                nans += 1;
            } else if opc == op::IS_INF {
                infs += 1;
            }
            i += wc;
        }
        assert_eq!(nans, 6, "ray_valid must check OpIsNan on all 6 origin/dir components");
        assert_eq!(infs, 6, "ray_valid must check OpIsInf on all 6 origin/dir components");
        validate_spirv(&spv).expect("self-validate ray_valid spirv");
        run_spirv_val(&spv);
    }

    #[test]
    fn wave64_on_wave32_retry_succeeds_for_divergent_lane_read() {
        crate::emit::set_host_max_wave(32);
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0x7d04_0080,
            0xbe82_246a,
            0xbf88_0002,
            0xd760_0000,
            256 | (128 << 9),
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [64, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build wave64 ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("wave64-on-wave32 retry should succeed");
        assert_ne!(sh.required_subgroup_size, Some(64));
        validate_spirv(&sh.spirv).expect("self-validate wave64 retry spirv");
        run_spirv_val(&sh.spirv);
    }

    #[test]
    #[ignore]
    fn sweep_wave12a_created_shaders() {
        crate::emit::set_host_max_wave(32);
        let bin_path = "/home/umceko/.cache/larp/cache/pipelines/created-shaders.bin";
        let data = std::fs::read(bin_path).expect("read created-shaders.bin");
        assert!(data.starts_with(b"VICPSHD1"));

        let target_cs: HashSet<u64> = [
            0xbe6ce5d849d51127, 0x922e1d0ee1e19a85, 0xce2378e5e8711aad, 0x2b17036bf3a1d615,
            0xf8a6133bfedc5759, 0x9d1d228b02e56a96, 0xb7953a05b189dfc1, 0x8dd8d739047fe557,
            0xb4db8c3785b6fbc5, 0x45f0c5430e25b956, 0x0bf394f8aa729a58, 0xbfad8c6743ac5977,
            0x2809db6c31de483d, 0x40bc5fd052acfdf4, 0xa953d5b93efe8424, 0xa53a7977fe762268,
            0xbad01f53f53248e5, 0x92c12c7a7d607a9a, 0xa14c1da4be7b9837, 0xc9da71da40af2e28,
            0x14264103296aa43a, 0xa1f6cdf8874960a9, 0x2cfa4a6ad9ef005a, 0xcf0742ec8079a6eb,
            0xfd6e1cbec58e93a9, 0xc6a4ca484a40cc64, 0xe07a678d3f79d4cd, 0xa26a38d61f256901,
            0xb22a16a178976e1b, 0x9bdd33d77fb8ca0f, 0x20b78ee12ecdb57d, 0xf133e35efed2a48a,
            0x17af15c4015cb4b6, 0xfdd56d97a806bcca, 0xf83f0ca30c60c3ac, 0x445c61b3089eb8f0,
            0xf8f712930c606707, 0x294e7cdd91ebd1f1, 0xa893b565f10994b2, 0xbe14e72d86362031,
            0xec34a3f2e09aed11, 0x904e1f56f1746c7a, 0xe7ba950e6f1e07a1,
        ]
        .into_iter()
        .collect();
        let bink_ps = 0x3bfe730f7e24ee1au64;

        let val_14 = |words: &[u32]| -> Result<(), String> {
            let mut bytes = Vec::with_capacity(words.len() * 4);
            for &w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            let mut child = std::process::Command::new("/usr/bin/spirv-val")
                .args(["--target-env", "vulkan1.4"])
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .expect("spawn spirv-val");
            {
                use std::io::Write;
                child.stdin.as_mut().unwrap().write_all(&bytes).unwrap();
            }
            let out = child.wait_with_output().unwrap();
            if out.status.success() {
                Ok(())
            } else {
                Err(String::from_utf8_lossy(&out.stderr).into_owned())
            }
        };

        let mut off = 8usize;
        let mut cs_found = 0usize;
        let mut cs_tr_ok = 0usize;
        let mut cs_val_ok = 0usize;
        let mut ms_total = 0usize;
        let mut ms_tr_ok = 0usize;
        let mut ms_val_ok = 0usize;
        let mut ms_tr_errs: HashMap<String, usize> = HashMap::new();
        let mut ms_val_errs: Vec<(u64, String)> = Vec::new();
        let mut bink_checked = false;

        while off + 4 <= data.len() {
            let len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            if off + len > data.len() {
                break;
            }
            let slice = &data[off..off + len];
            off += len;
            let Ok(c) = Container::parse(slice) else {
                continue;
            };
            let h = u64::from_le_bytes(slice[4..12].try_into().unwrap());
            let hash_alt = by_hash::hash(&c);
            let is_bink = h == bink_ps || hash_alt == bink_ps;
            let is_cs = target_cs.contains(&h) || target_cs.contains(&hash_alt);

            if is_bink {
                let sh = translate_spirv(slice).expect("translate bink ps");
                val_14(&sh.spirv).expect("spirv-val bink ps");
                let _ = std::fs::create_dir_all("/projects/.hz-tmp/larp-vk/wave12a");
                std::fs::write(
                    "/projects/.hz-tmp/larp-vk/wave12a/ps_3bfe730f7e24ee1a.spv",
                    sh.spirv_bytes(),
                )
                .expect("write bink spv");
                bink_checked = true;
            }
            if is_cs {
                cs_found += 1;
                match translate_spirv(slice) {
                    Ok(sh) => {
                        cs_tr_ok += 1;
                        match val_14(&sh.spirv) {
                            Ok(()) => cs_val_ok += 1,
                            Err(e) => eprintln!("CS VAL FAIL {h:016x}/{hash_alt:016x}: {e}"),
                        }
                    }
                    Err(e) => eprintln!("CS TR FAIL {h:016x}/{hash_alt:016x}: {e}"),
                }
            }
            if let Ok(native) = crate::emit::translated_program(&c)
                && native.stage == HwStage::Ms
            {
                ms_total += 1;
                match translate_spirv(slice) {
                    Ok(sh) => {
                        ms_tr_ok += 1;
                        match val_14(&sh.spirv) {
                            Ok(()) => ms_val_ok += 1,
                            Err(e) => {
                                if ms_val_errs.len() < 10 {
                                    ms_val_errs.push((hash_alt, e));
                                }
                            }
                        }
                    }
                    Err(e) => {
                        *ms_tr_errs.entry(format!("{e}")).or_default() += 1;
                    }
                }
            }
        }
        eprintln!(
            "WAVE12A SWEEP: bink_checked={bink_checked} | CS {cs_val_ok}/{cs_tr_ok}/{cs_found} | MS {ms_val_ok}/{ms_tr_ok}/{ms_total}"
        );
        for (k, v) in &ms_tr_errs {
            eprintln!("  MS TR ERR ({v}): {k}");
        }
        for (h, e) in &ms_val_errs {
            eprintln!("  MS VAL ERR {h:016x}: {e}");
        }
        assert!(bink_checked, "bink ps 3bfe730f7e24ee1a not found");
        assert_eq!(cs_val_ok, cs_found, "all target CS must pass spirv-val");
        assert_eq!(ms_val_ok, ms_tr_ok, "all translated MS must pass spirv-val");
    }

    #[test]
    fn mesh_skips_divergent_gs_alloc_barrier_and_uses_console_lane_id() {
        crate::emit::set_host_max_wave(32);
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xd765_0000,
            193 | (128 << 9),
            0x7d04_0080,
            0xbe82_246a,
            0xbf88_0002,
            0xbf90_0009,
            0xbf8a_0000,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: Vec::new(),
                clip_cntl: 0,
                threads: 128,
                max_vertices: 128,
                max_primitives: 128,
                topology: 2,
                lds_bytes: 256,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build mesh ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate mesh shader");
        let mut has_barrier = false;
        let mut has_sg_lane = false;
        let mut i = 5usize;
        while i < sh.spirv.len() {
            let wc = (sh.spirv[i] >> 16) as usize;
            let opc = (sh.spirv[i] & 0xffff) as u16;
            if opc == op::CONTROL_BARRIER {
                has_barrier = true;
            }
            if opc == op::DECORATE
                && wc >= 4
                && sh.spirv[i + 2] == dec::BUILTIN
                && sh.spirv[i + 3] == builtin::SUBGROUP_LOCAL_INVOCATION_ID
            {
                has_sg_lane = true;
            }
            i += wc;
        }
        assert!(!has_barrier, "s_barrier dominated by GS_ALLOC_REQ must be omitted");
        assert!(!has_sg_lane, "wave64 mesh shader must use LocalInvocationIndex & 63, not SubgroupLocalInvocationId");
        validate_spirv(&sh.spirv).expect("self-validate mesh spirv");
        run_spirv_val(&sh.spirv);
    }

    #[test]
    fn routed_dag_uses_single_route_var_pooled_phis_and_is_deterministic() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xbf06_8000,
            0xbf85_0003,
            0xbf06_8101,
            0xbf85_0002,
            0xbe82_0381,
            0xbf82_0002,
            0xbf06_8202,
            0xbf85_0001,
            0xbe82_0382,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [32, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build dag ir");
        let sh1 = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate dag 1");
        let sh2 = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate dag 2");
        assert_eq!(sh1.spirv, sh2.spirv, "SPIR-V output must be deterministic");
        let mut switches = 0usize;
        let mut i = 5usize;
        while i < sh1.spirv.len() {
            let wc = (sh1.spirv[i] >> 16) as usize;
            let opc = (sh1.spirv[i] & 0xffff) as u16;
            if opc == op::SWITCH {
                switches += 1;
            }
            i += wc;
        }
        assert_eq!(switches, 0, "pure selection routing should not emit OpSwitch");
        validate_spirv(&sh1.spirv).expect("self-validate dag spirv");
        run_spirv_val(&sh1.spirv);
    }

    #[test]
    fn invariant_position_no_contraction_and_unique_mesh_exec_modes() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let vs_words: &[u32] = &[
            0x7e00_0d00,
            0x1000_00f4,
            0x0600_00f0,
            0xf800_08cf,
            0x0000_0000,
            0xbf81_0000,
        ];
        let mut vs_code = Vec::with_capacity(vs_words.len() * 4);
        for &w in vs_words {
            vs_code.extend_from_slice(&w.to_le_bytes());
        }
        let vs_native = NativeProgram {
            stage: HwStage::Vs,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Vs {
                inputs: Vec::new(),
                outputs: Vec::new(),
            },
            code: vs_code,
        };
        let vs_p = crate::spill::build(&vs_native).expect("build vs ir");
        let vs_sh = translate_spirv_built(&c, &vs_native, &vs_p, &SpirvOptions::default())
            .expect("translate vs shader");
        let mut pos_id = None;
        let mut invariant_ids = HashSet::new();
        let mut no_contraction_ids = HashSet::new();
        let mut fmul_ids = HashSet::new();
        let mut fadd_ids = HashSet::new();
        let mut i = 5usize;
        while i < vs_sh.spirv.len() {
            let wc = (vs_sh.spirv[i] >> 16) as usize;
            let opc = (vs_sh.spirv[i] & 0xffff) as u16;
            if opc == op::DECORATE && wc >= 3 {
                let target = vs_sh.spirv[i + 1];
                let d = vs_sh.spirv[i + 2];
                if d == dec::BUILTIN && wc >= 4 && vs_sh.spirv[i + 3] == builtin::POSITION {
                    pos_id = Some(target);
                } else if d == dec::INVARIANT {
                    invariant_ids.insert(target);
                } else if d == dec::NO_CONTRACTION {
                    no_contraction_ids.insert(target);
                }
            } else if opc == op::F_MUL && wc >= 3 {
                fmul_ids.insert(vs_sh.spirv[i + 2]);
            } else if opc == op::F_ADD && wc >= 3 {
                fadd_ids.insert(vs_sh.spirv[i + 2]);
            }
            i += wc;
        }
        let pos = pos_id.expect("VS must emit BuiltIn Position");
        assert!(invariant_ids.contains(&pos), "VS Position must be decorated Invariant");
        assert!(!fmul_ids.is_empty() && fmul_ids.iter().all(|id| no_contraction_ids.contains(id)));
        assert!(!fadd_ids.is_empty() && fadd_ids.iter().all(|id| no_contraction_ids.contains(id)));
        validate_spirv(&vs_sh.spirv).expect("self-validate vs spirv");
        run_spirv_val(&vs_sh.spirv);

        let ms_words: &[u32] = &[0xf800_08cf, 0x0000_0000, 0xbf81_0000];
        let mut ms_code = Vec::with_capacity(ms_words.len() * 4);
        for &w in ms_words {
            ms_code.extend_from_slice(&w.to_le_bytes());
        }
        let ms_native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: Vec::new(),
                clip_cntl: 0,
                threads: 32,
                max_vertices: 64,
                max_primitives: 64,
                topology: 2,
                lds_bytes: 0,
            }),
            code: ms_code,
        };
        let ms_p = crate::spill::build(&ms_native).expect("build ms ir");
        let ms_sh = translate_spirv_built(&c, &ms_native, &ms_p, &SpirvOptions::default())
            .expect("translate ms shader");
        let mut ms_pos_id = None;
        let mut ms_inv_ids = HashSet::new();
        let mut exec_modes = HashSet::new();
        let mut i = 5usize;
        while i < ms_sh.spirv.len() {
            let wc = (ms_sh.spirv[i] >> 16) as usize;
            let opc = (ms_sh.spirv[i] & 0xffff) as u16;
            if opc == op::EXECUTION_MODE && wc >= 3 {
                assert!(
                    exec_modes.insert((ms_sh.spirv[i + 1], ms_sh.spirv[i + 2])),
                    "duplicate mesh OpExecutionMode {}",
                    ms_sh.spirv[i + 2]
                );
            } else if opc == op::DECORATE && wc >= 3 {
                let target = ms_sh.spirv[i + 1];
                let d = ms_sh.spirv[i + 2];
                if d == dec::BUILTIN && wc >= 4 && ms_sh.spirv[i + 3] == builtin::POSITION {
                    ms_pos_id = Some(target);
                } else if d == dec::INVARIANT {
                    ms_inv_ids.insert(target);
                }
            }
            i += wc;
        }
        let ms_pos = ms_pos_id.expect("MS must emit BuiltIn Position");
        assert!(ms_inv_ids.contains(&ms_pos), "MS Position must be decorated Invariant");
        validate_spirv(&ms_sh.spirv).expect("self-validate ms spirv");
        run_spirv_val(&ms_sh.spirv);
    }

    #[test]
    fn integer_image_load_and_store_emit_typed_image_types() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let check_case = |alu_word: u32, want_signed: u32| {
            let words: &[u32] = &[
                0xbe81_0380,
                0xf40c_0100,
                0xfa00_0000,
                0xf40c_0300,
                0xfa00_0020,
                0xf000_0108,
                0x0001_0200,
                alu_word,
                0xf020_0f08,
                0x0003_0200,
                0xbf81_0000,
            ];
            let mut code = Vec::with_capacity(words.len() * 4);
            for &w in words {
                code.extend_from_slice(&w.to_le_bytes());
            }
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 8,
                layout: vec![crate::RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                }],
                used: vec![
                    crate::native::UsedResource {
                        kind: crate::native::ResourceType::Srv,
                        root: RootType::Table,
                        table_offset_dwords: 0,
                        lower_bound: 0,
                        stride: 0,
                        dwords: 8,
                        user_data: 0,
                        slot: 0,
                    },
                    crate::native::UsedResource {
                        kind: crate::native::ResourceType::Uav,
                        root: RootType::Table,
                        table_offset_dwords: 8,
                        lower_bound: 0,
                        stride: 0,
                        dwords: 8,
                        user_data: 0,
                        slot: 0,
                    },
                ],
                io: StageIo::Cs(crate::native::ComputeIo {
                    threads: [32, 1, 1],
                    rsrc2: 0,
                }),
                code,
            };
            let p = crate::spill::build(&native).expect("build image ir");
            let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
                .expect("translate image shader");
            let mut int_types = HashMap::new();
            let mut sampled_int_imgs = 0usize;
            let mut storage_int_imgs = 0usize;
            let mut i = 5usize;
            while i < sh.spirv.len() {
                let wc = (sh.spirv[i] >> 16) as usize;
                let opc = (sh.spirv[i] & 0xffff) as u16;
                if opc == op::TYPE_INT && wc >= 4 {
                    int_types.insert(sh.spirv[i + 1], (sh.spirv[i + 2], sh.spirv[i + 3]));
                } else if opc == op::TYPE_IMAGE && wc >= 9 {
                    if let Some(&(32, signed)) = int_types.get(&sh.spirv[i + 2]) {
                        if signed == want_signed {
                            if sh.spirv[i + 7] == 1 {
                                sampled_int_imgs += 1;
                            } else if sh.spirv[i + 7] == 2 {
                                storage_int_imgs += 1;
                            }
                        }
                    }
                }
                i += wc;
            }
            assert!(sampled_int_imgs > 0, "expected OpTypeImage with int sampled_ty (signed={want_signed}) for image_load");
            assert!(storage_int_imgs > 0, "expected OpTypeImage with int sampled_ty (signed={want_signed}) for image_store");
            validate_spirv(&sh.spirv).expect("self-validate int image spirv");
            run_spirv_val(&sh.spirv);
        };
        check_case(0x4a04_0481, 0);
        check_case(0x3004_0481, 1);
    }

    #[test]
    fn wave64_cs_readfirstlane_enables_split_wave64_on_wave32() {
        crate::emit::set_host_max_wave(32);
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[0x7e00_0500, 0xbf81_0000];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [64, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build readfirstlane ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate readfirstlane cs");
        assert_eq!(sh.required_subgroup_size, Some(32));
        let mut has_barrier = false;
        let mut i = 5usize;
        while i < sh.spirv.len() {
            let wc = (sh.spirv[i] >> 16) as usize;
            let opc = (sh.spirv[i] & 0xffff) as u16;
            if opc == op::CONTROL_BARRIER {
                has_barrier = true;
            }
            i += wc;
        }
        assert!(has_barrier, "wave64 CS with non-waterfall v_readfirstlane_b32 must emit split_wave64 barrier");
        validate_spirv(&sh.spirv).expect("self-validate readfirstlane cs");
        run_spirv_val(&sh.spirv);
    }

    #[test]
    fn buffer_load_format_with_int_use_emits_uint_texel_buffer() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xbe81_0380,
            0xf408_0100,
            0xfa00_0000,
            0xf40c_0300,
            0xfa00_0020,
            0xe000_2000,
            0x8001_0200,
            0x4a04_0481,
            0xf020_0f08,
            0x0003_0200,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![crate::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
            ],
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [32, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build texel buffer ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate texel buffer shader");
        let mut uint_ids = std::collections::HashSet::new();
        let mut float_ids = std::collections::HashSet::new();
        let mut uint_buf_imgs = 0usize;
        let mut float_buf_imgs = 0usize;
        let mut i = 5usize;
        while i < sh.spirv.len() {
            let wc = (sh.spirv[i] >> 16) as usize;
            let opc = (sh.spirv[i] & 0xffff) as u16;
            if opc == op::TYPE_INT && wc >= 4 && sh.spirv[i + 2] == 32 && sh.spirv[i + 3] == 0 {
                uint_ids.insert(sh.spirv[i + 1]);
            } else if opc == op::TYPE_FLOAT && wc >= 3 && sh.spirv[i + 2] == 32 {
                float_ids.insert(sh.spirv[i + 1]);
            } else if opc == op::TYPE_IMAGE && wc >= 9 && sh.spirv[i + 3] == types::dim::BUFFER {
                if uint_ids.contains(&sh.spirv[i + 2]) {
                    uint_buf_imgs += 1;
                } else if float_ids.contains(&sh.spirv[i + 2]) {
                    float_buf_imgs += 1;
                }
            }
            i += wc;
        }
        assert!(uint_buf_imgs > 0, "expected OpTypeImage %uint Buffer for integer buffer_load_format_x");
        assert_eq!(float_buf_imgs, 0, "buffer_load_format_x with integer use must not emit %float Buffer");
        validate_spirv(&sh.spirv).expect("self-validate texel buffer spirv");
        run_spirv_val(&sh.spirv);
    }

    #[test]
    fn image_load_direct_u32_use_beats_phi_f32_use() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xbe81_0380,
            0xf40c_0100,
            0xfa00_0000,
            0xf40c_0300,
            0xfa00_0020,
            0xf000_0108,
            0x0001_0200,
            0x3606_048f,
            0xbf06_8002,
            0xbf84_0001,
            0x7e04_02f2,
            0x0604_0502,
            0x4a06_0702,
            0xf020_0f08,
            0x0003_0300,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![crate::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
            ],
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [32, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build phi image ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate phi image shader");
        let mut uint_ids = std::collections::HashSet::new();
        let mut float_ids = std::collections::HashSet::new();
        let mut sampled_uint_2d = 0usize;
        let mut sampled_float_2d = 0usize;
        let mut i = 5usize;
        while i < sh.spirv.len() {
            let wc = (sh.spirv[i] >> 16) as usize;
            let opc = (sh.spirv[i] & 0xffff) as u16;
            if opc == op::TYPE_INT && wc >= 4 && sh.spirv[i + 2] == 32 && sh.spirv[i + 3] == 0 {
                uint_ids.insert(sh.spirv[i + 1]);
            } else if opc == op::TYPE_FLOAT && wc >= 3 && sh.spirv[i + 2] == 32 {
                float_ids.insert(sh.spirv[i + 1]);
            } else if opc == op::TYPE_IMAGE
                && wc >= 9
                && sh.spirv[i + 3] == types::dim::DIM_2D
                && sh.spirv[i + 7] == 1
            {
                if uint_ids.contains(&sh.spirv[i + 2]) {
                    sampled_uint_2d += 1;
                } else if float_ids.contains(&sh.spirv[i + 2]) {
                    sampled_float_2d += 1;
                }
            }
            i += wc;
        }
        assert!(sampled_uint_2d > 0, "expected OpTypeImage %uint 2D for direct u32 image_load");
        assert_eq!(sampled_float_2d, 0, "PHI float use must not override direct u32 image_load");
        validate_spirv(&sh.spirv).expect("self-validate phi image spirv");
        run_spirv_val(&sh.spirv);
    }

    #[test]
    fn image_load_to_ds_or_b32_and_ds_read_to_image_store_emit_uint_images() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xbe81_0380,
            0xf40c_0100,
            0xfa00_0000,
            0xf40c_0300,
            0xfa00_0020,
            0xf000_0108,
            0x0001_0200,
            0xd828_0000,
            0x0000_0200,
            0xbf8a_0000,
            0xd8d8_0000,
            0x0300_0000,
            0xf020_0f08,
            0x0003_0300,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![crate::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
            ],
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [32, 1, 1],
                rsrc2: 1 << 15,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build lds image ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate lds image shader");
        let mut uint_ids = std::collections::HashSet::new();
        let mut float_ids = std::collections::HashSet::new();
        let mut sampled_uint = 0usize;
        let mut storage_uint = 0usize;
        let mut any_float = 0usize;
        let mut i = 5usize;
        while i < sh.spirv.len() {
            let wc = (sh.spirv[i] >> 16) as usize;
            let opc = (sh.spirv[i] & 0xffff) as u16;
            if opc == op::TYPE_INT && wc >= 4 && sh.spirv[i + 2] == 32 && sh.spirv[i + 3] == 0 {
                uint_ids.insert(sh.spirv[i + 1]);
            } else if opc == op::TYPE_FLOAT && wc >= 3 && sh.spirv[i + 2] == 32 {
                float_ids.insert(sh.spirv[i + 1]);
            } else if opc == op::TYPE_IMAGE && wc >= 9 && sh.spirv[i + 3] == types::dim::DIM_2D {
                if uint_ids.contains(&sh.spirv[i + 2]) {
                    if sh.spirv[i + 7] == 1 {
                        sampled_uint += 1;
                    } else if sh.spirv[i + 7] == 2 {
                        storage_uint += 1;
                    }
                } else if float_ids.contains(&sh.spirv[i + 2]) {
                    any_float += 1;
                }
            }
            i += wc;
        }
        assert!(sampled_uint > 0, "image_load -> ds_or_b32 must emit OpTypeImage %uint (sampled=1)");
        assert!(storage_uint > 0, "ds_read_b32 -> image_store must emit OpTypeImage %uint (sampled=2)");
        assert_eq!(any_float, 0, "LDS integer bitmask load/store must not emit %float OpTypeImage");
        validate_spirv(&sh.spirv).expect("self-validate lds image spirv");
        run_spirv_val(&sh.spirv);
    }

    #[test]
    fn barrier_before_uav_store_in_rpo_emits_workgroup_uav_memory_semantics() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xbe81_0380,
            0xf40c_0300,
            0xfa00_0000,
            0xbf8a_0000,
            0xf020_0f08,
            0x0003_0000,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![crate::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![crate::native::UsedResource {
                kind: crate::native::ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [32, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build barrier ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate barrier shader");
        let mut const_u32: HashMap<u32, u32> = HashMap::new();
        let mut found_uav_barrier = false;
        let mut i = 5usize;
        while i < sh.spirv.len() {
            let wc = (sh.spirv[i] >> 16) as usize;
            let opc = (sh.spirv[i] & 0xffff) as u16;
            if opc == op::CONSTANT && wc >= 4 {
                const_u32.insert(sh.spirv[i + 2], sh.spirv[i + 3]);
            } else if opc == op::CONTROL_BARRIER && wc >= 4 {
                let mem_scope = const_u32.get(&sh.spirv[i + 2]).copied();
                let sem = const_u32.get(&sh.spirv[i + 3]).copied().unwrap_or(0);
                let want_sem = types::mem_sem::UNIFORM_MEMORY | types::mem_sem::IMAGE_MEMORY;
                if mem_scope == Some(types::scope::WORKGROUP) && (sem & want_sem) == want_sem {
                    found_uav_barrier = true;
                }
            }
            i += wc;
        }
        assert!(found_uav_barrier, "s_barrier before non-coherent UAV store must emit WORKGROUP scope + UNIFORM_MEMORY | IMAGE_MEMORY");
        validate_spirv(&sh.spirv).expect("self-validate barrier spirv");
        run_spirv_val(&sh.spirv);
    }

    #[test]
    fn image_sample_c_emits_depth_image_and_passes_spirv_val() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xbe81_0380,
            0xf40c_0100,
            0xfa00_0000,
            0xf408_0300,
            0xfa00_0020,
            0xf40c_0500,
            0xfa00_0030,
            0xf0bc_0108,
            0x0061_0200,
            0xf020_0f08,
            0x0005_0200,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![crate::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Sampler,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 12,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
            ],
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [32, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build sample_c ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate sample_c shader");
        let mut depth_imgs = 0usize;
        let mut i = 5usize;
        while i < sh.spirv.len() {
            let wc = (sh.spirv[i] >> 16) as usize;
            let opc = (sh.spirv[i] & 0xffff) as u16;
            if opc == op::TYPE_IMAGE
                && wc >= 9
                && sh.spirv[i + 3] == types::dim::DIM_2D
                && sh.spirv[i + 4] == 1
                && sh.spirv[i + 7] == 1
            {
                depth_imgs += 1;
            }
            i += wc;
        }
        assert!(depth_imgs > 0, "image_sample_c_lz must emit OpTypeImage with Depth=1");
        validate_spirv(&sh.spirv).expect("self-validate sample_c spirv");
        run_spirv_val(&sh.spirv);
    }

    fn with_host_wave32<R>(wave32: bool, f: impl FnOnce() -> R) -> R {
        let was = crate::emit::lower::TEST_HOST_WAVE32.replace(Some(wave32));
        let r = f();
        crate::emit::lower::TEST_HOST_WAVE32.set(was);
        r
    }

    fn count_spv_op(words: &[u32], target_op: u16) -> usize {
        let mut n = 0usize;
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let opc = (words[i] & 0xffff) as u16;
            if wc == 0 || i + wc > words.len() {
                break;
            }
            if opc == target_op {
                n += 1;
            }
            i += wc;
        }
        n
    }

    fn count_spv_op_in_entry(words: &[u32], target_op: u16) -> usize {
        let mut entry_fn = None;
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let opc = (words[i] & 0xffff) as u16;
            if wc == 0 || i + wc > words.len() {
                break;
            }
            if opc == op::ENTRY_POINT && wc >= 3 {
                entry_fn = Some(words[i + 2]);
                break;
            }
            i += wc;
        }
        let Some(entry_fn) = entry_fn else {
            return 0;
        };
        let mut in_entry = false;
        let mut n = 0usize;
        i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let opc = (words[i] & 0xffff) as u16;
            if wc == 0 || i + wc > words.len() {
                break;
            }
            if opc == op::FUNCTION && wc >= 3 {
                in_entry = words[i + 2] == entry_fn;
            } else if opc == op::FUNCTION_END {
                in_entry = false;
            } else if in_entry && opc == target_op {
                n += 1;
            }
            i += wc;
        }
        n
    }

    fn collect_barriers(words: &[u32]) -> Vec<(Option<u32>, Option<u32>, Option<u32>)> {
        let mut const_u32: HashMap<u32, u32> = HashMap::new();
        let mut out = Vec::new();
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let opc = (words[i] & 0xffff) as u16;
            if wc == 0 || i + wc > words.len() {
                break;
            }
            if opc == op::CONSTANT && wc >= 4 {
                const_u32.insert(words[i + 2], words[i + 3]);
            } else if opc == op::CONTROL_BARRIER && wc >= 4 {
                out.push((
                    const_u32.get(&words[i + 1]).copied(),
                    const_u32.get(&words[i + 2]).copied(),
                    const_u32.get(&words[i + 3]).copied(),
                ));
            }
            i += wc;
        }
        out
    }

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        code
    }

    #[test]
    fn b1_wave32_readfirstlane_elision_scalar_made_uniform_and_divergent() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let build_cs = |words: &[u32]| NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout: vec![
                crate::RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                crate::RootParam {
                    root: RootType::Descriptor,
                    table_offset_dwords: 0,
                    sgprs: 2,
                    base_register: 0,
                    user_data: 4,
                    slot: 0,
                },
            ],
            used: vec![crate::native::UsedResource {
                kind: crate::native::ResourceType::Uav,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 0,
                user_data: 4,
                slot: 0,
            }],
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [64, 1, 1],
                rsrc2: 0,
            }),
            code: words_to_bytes(words),
        };

        let store_v2: [u32; 2] = [
            (0x37 << 26) | (0x1c << 18) | (2 << 14),
            (4 << 16) | (2 << 8),
        ];
        let made_unguarded: &[u32] = &[
            0x7e02_0200,
            0x7e0c_0501,
            0x4a04_0006,
            store_v2[0],
            store_v2[1],
            0xbf81_0000,
        ];
        let made_guarded: &[u32] = &[
            (0x35 << 26) | (0x0d2 << 16),
            (128 << 9) | 256,
            (0x35 << 26) | (0x103 << 16) | 1,
            (1 << 9),
            0x7e0c_0501,
            0x4a04_0006,
            store_v2[0],
            store_v2[1],
            0xbf81_0000,
        ];
        let uniform_non_plain: &[u32] = &[
            (0x35 << 26) | (0x157 << 16) | 1,
            (2 << 18) | (1 << 9),
            0x7e0c_0501,
            0x4a04_0006,
            store_v2[0],
            store_v2[1],
            0xbf81_0000,
        ];
        let divergent: &[u32] = &[
            0x7e0c_0500,
            0x4a04_0006,
            store_v2[0],
            store_v2[1],
            0xbf81_0000,
        ];

        with_host_wave32(true, || {
            let nat = build_cs(made_unguarded);
            let p = crate::spill::build(&nat).expect("build made unguarded");
            let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                .expect("translate made unguarded wave32");
            assert_eq!(sh.required_subgroup_size, Some(32));
            assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 0);
            assert_eq!(count_spv_op(&sh.spirv, op::GROUP_NON_UNIFORM_BROADCAST_FIRST), 0);
            validate_spirv(&sh.spirv).expect("self-validate made unguarded wave32");
            run_spirv_val(&sh.spirv);

            let nat = build_cs(made_guarded);
            let p = crate::spill::build(&nat).expect("build made guarded");
            let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                .expect("translate made guarded wave32");
            assert_eq!(sh.required_subgroup_size, Some(32));
            assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 0);
            assert_eq!(count_spv_op(&sh.spirv, op::GROUP_NON_UNIFORM_BROADCAST_FIRST), 0);
            validate_spirv(&sh.spirv).expect("self-validate made guarded wave32");
            run_spirv_val(&sh.spirv);

            let nat = build_cs(uniform_non_plain);
            let p = crate::spill::build(&nat).expect("build uniform non-plain");
            let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                .expect("translate uniform non-plain wave32");
            assert_eq!(sh.required_subgroup_size, Some(32));
            assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 0);
            assert_eq!(count_spv_op(&sh.spirv, op::GROUP_NON_UNIFORM_BROADCAST_FIRST), 1);
            validate_spirv(&sh.spirv).expect("self-validate uniform non-plain wave32");
            run_spirv_val(&sh.spirv);

            let nat = build_cs(divergent);
            let p = crate::spill::build(&nat).expect("build divergent");
            let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                .expect("translate divergent wave32");
            assert_eq!(sh.required_subgroup_size, Some(32));
            assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 2);
            validate_spirv(&sh.spirv).expect("self-validate divergent wave32");
            run_spirv_val(&sh.spirv);
        });

        with_host_wave32(false, || {
            for words in [made_unguarded, made_guarded, uniform_non_plain, divergent] {
                let nat = build_cs(words);
                let p = crate::spill::build(&nat).expect("build wave64 case");
                let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                    .expect("translate wave64 case");
                assert_eq!(sh.required_subgroup_size, Some(64));
                assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 0);
                validate_spirv(&sh.spirv).expect("self-validate wave64 case");
                run_spirv_val(&sh.spirv);
            }
        });
    }

    #[test]
    fn b2_wave32_lds_left_elides_consecutive_read_barriers_and_keeps_hazards() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let build_lds_cs = |words: &[u32]| NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [64, 1, 1],
                rsrc2: 1 << 15,
            }),
            code: words_to_bytes(words),
        };
        let multi_read: &[u32] = &[
            0xd828_0000,
            0x0000_0200,
            0xd8d8_0000,
            0x0300_0000,
            0xd8d8_0000,
            0x0400_0000,
            0xd8d8_0000,
            0x0500_0000,
            0xbf81_0000,
        ];
        let alternating: &[u32] = &[
            0xd834_0000,
            0x0000_0200,
            0xd8d8_0000,
            0x0300_0000,
            0xd834_0000,
            0x0000_0300,
            0xd8d8_0000,
            0x0400_0000,
            0xbf81_0000,
        ];

        with_host_wave32(true, || {
            let nat = build_lds_cs(multi_read);
            let p = crate::spill::build(&nat).expect("build lds multi_read");
            let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                .expect("translate lds multi_read wave32");
            assert_eq!(sh.required_subgroup_size, Some(32));
            assert_eq!(sh.lds_meetings, [2, 2]);
            assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 2);
            validate_spirv(&sh.spirv).expect("self-validate lds multi_read wave32");
            run_spirv_val(&sh.spirv);

            let nat = build_lds_cs(alternating);
            let p = crate::spill::build(&nat).expect("build lds alternating");
            let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                .expect("translate lds alternating wave32");
            assert_eq!(sh.required_subgroup_size, Some(32));
            assert_eq!(sh.lds_meetings, [4, 0]);
            assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 4);
            validate_spirv(&sh.spirv).expect("self-validate lds alternating wave32");
            run_spirv_val(&sh.spirv);
        });

        with_host_wave32(false, || {
            for words in [multi_read, alternating] {
                let nat = build_lds_cs(words);
                let p = crate::spill::build(&nat).expect("build lds wave64");
                let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                    .expect("translate lds wave64");
                assert_eq!(sh.required_subgroup_size, Some(64));
                assert_eq!(sh.lds_meetings, [0, 0]);
                assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 0);
                validate_spirv(&sh.spirv).expect("self-validate lds wave64");
                run_spirv_val(&sh.spirv);
            }
        });
    }

    #[test]
    fn b3_s_barrier_narrows_to_workgroup_and_keeps_device_for_cross_group_ops() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let uav_mem = types::mem_sem::UNIFORM_MEMORY | types::mem_sem::IMAGE_MEMORY;

        let pure_lds_words: &[u32] = &[
            0xd834_0000,
            0x0000_0200,
            0xbf8a_0000,
            0xd8d8_0000,
            0x0300_0000,
            0xbf81_0000,
        ];
        for wave32 in [true, false] {
            with_host_wave32(wave32, || {
                let nat = NativeProgram {
                    stage: HwStage::Cs,
                    wave64: false,
                    vgprs: 8,
                    layout: Vec::new(),
                    used: Vec::new(),
                    io: StageIo::Cs(crate::native::ComputeIo {
                        threads: [32, 1, 1],
                        rsrc2: 1 << 15,
                    }),
                    code: words_to_bytes(pure_lds_words),
                };
                let p = crate::spill::build(&nat).expect("build pure lds barrier");
                let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                    .expect("translate pure lds barrier");
                let bars = collect_barriers(&sh.spirv);
                assert_eq!(bars.len(), 1);
                let (exec, mem, sem) = bars[0];
                assert_eq!(exec, Some(types::scope::WORKGROUP));
                assert_eq!(mem, Some(types::scope::WORKGROUP));
                assert_eq!(
                    sem,
                    Some(types::mem_sem::ACQUIRE_RELEASE | types::mem_sem::WORKGROUP_MEMORY)
                );
                validate_spirv(&sh.spirv).expect("self-validate pure lds barrier");
                run_spirv_val(&sh.spirv);
            });
        }

        let uav_prelude: &[u32] = &[0xbe81_0380, 0xf408_0100, 0xfa00_0000];
        let build_uav_cs = |tail: &[u32]| {
            let mut words = uav_prelude.to_vec();
            words.extend_from_slice(tail);
            words.push(0xbf81_0000);
            NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 8,
                layout: vec![crate::RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                }],
                used: vec![crate::native::UsedResource {
                    kind: crate::native::ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                }],
                io: StageIo::Cs(crate::native::ComputeIo {
                    threads: [32, 1, 1],
                    rsrc2: 0,
                }),
                code: words_to_bytes(&words),
            }
        };

        let atomic_tail: &[u32] = &[
            (0x38 << 26) | (0x32 << 18),
            (0x80 << 24) | (1 << 16) | (1 << 8),
            0xbf8a_0000,
        ];
        let glc_store_tail: &[u32] = &[
            (0x38 << 26) | (0x1c << 18) | (1 << 14),
            (0x80 << 24) | (1 << 16) | (1 << 8),
            0xbf8a_0000,
        ];
        let gl0_inv_tail: &[u32] = &[
            (0x38 << 26) | (0x1c << 18),
            (0x80 << 24) | (1 << 16) | (1 << 8),
            (0x38 << 26) | (0x71 << 18),
            (0x80 << 24) | (1 << 16),
            0xbf8a_0000,
        ];
        let vscnt_tail: &[u32] = &[
            (0x38 << 26) | (0x1c << 18),
            (0x80 << 24) | (1 << 16) | (1 << 8),
            (0xB << 28) | (0x17 << 23) | (0x7d << 16),
            0xbf8a_0000,
        ];

        for (label, tail) in [
            ("buffer_atomic_add", atomic_tail),
            ("glc_store", glc_store_tail),
            ("buffer_gl0_inv", gl0_inv_tail),
            ("s_waitcnt_vscnt", vscnt_tail),
        ] {
            for wave32 in [true, false] {
                with_host_wave32(wave32, || {
                    let nat = build_uav_cs(tail);
                    let p = crate::spill::build(&nat).expect(label);
                    let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                        .expect(label);
                    let bars = collect_barriers(&sh.spirv);
                    assert!(
                        bars.iter().any(|&(exec, mem, sem)| {
                            exec == Some(types::scope::WORKGROUP)
                                && mem == Some(types::scope::DEVICE)
                                && sem.is_some_and(|s| (s & uav_mem) == uav_mem)
                        }),
                        "{label} (wave32={wave32}) must keep DEVICE memory scope: {bars:?}"
                    );
                    validate_spirv(&sh.spirv).expect(label);
                    run_spirv_val(&sh.spirv);
                });
            }
        }
    }

    #[test]
    fn b6_dwordxn_root_bda_emits_single_helper_call_per_vector_op_wave32_and_wave64() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xbe84_0300,
            0xbe85_0301,
            0xbe86_03c1,
            0xbe87_03ff,
            0x0002_7000,
            (0x3d << 26) | (0x0a << 18) | (8 << 6) | (4 >> 1),
            125 << 25,
            (0x38 << 26) | (0x0e << 18),
            (0x80 << 24) | ((4 >> 2) << 16) | (10 << 8),
            (0x37 << 26) | (0x0d << 18) | (2 << 14),
            (1 << 24),
            (0x37 << 26) | (0x0f << 18) | (2 << 14) | 16,
            (3 << 24),
            (0x37 << 26) | (0x0e << 18) | (2 << 14) | 32,
            (6 << 24),
            (0x25 << 25) | (6 << 17) | (6 << 9) | 8,
            (0x25 << 25) | (7 << 17) | (7 << 9) | (256 + 10),
            (0x25 << 25) | (8 << 17) | (8 << 9) | (256 + 3),
            (0x25 << 25) | (9 << 17) | (9 << 9) | (256 + 5),
            (0x37 << 26) | (0x1d << 18) | (2 << 14),
            (2 << 16) | (1 << 8),
            (0x37 << 26) | (0x1f << 18) | (2 << 14) | 16,
            (2 << 16) | (3 << 8),
            (0x37 << 26) | (0x1e << 18) | (2 << 14) | 32,
            (2 << 16) | (6 << 8),
            0xbf81_0000,
        ];
        for wave32 in [true, false] {
            with_host_wave32(wave32, || {
                let nat = NativeProgram {
                    stage: HwStage::Cs,
                    wave64: true,
                    vgprs: 16,
                    layout: vec![
                        crate::RootParam {
                            root: RootType::Descriptor,
                            table_offset_dwords: 0,
                            sgprs: 2,
                            base_register: 0,
                            user_data: 0,
                            slot: 0,
                        },
                        crate::RootParam {
                            root: RootType::Descriptor,
                            table_offset_dwords: 0,
                            sgprs: 2,
                            base_register: 0,
                            user_data: 2,
                            slot: 0,
                        },
                    ],
                    used: vec![
                        crate::native::UsedResource {
                            kind: crate::native::ResourceType::Srv,
                            root: RootType::Descriptor,
                            table_offset_dwords: 0,
                            lower_bound: 0,
                            stride: 0,
                            dwords: 0,
                            user_data: 0,
                            slot: 0,
                        },
                        crate::native::UsedResource {
                            kind: crate::native::ResourceType::Uav,
                            root: RootType::Descriptor,
                            table_offset_dwords: 0,
                            lower_bound: 0,
                            stride: 0,
                            dwords: 0,
                            user_data: 2,
                            slot: 0,
                        },
                    ],
                    io: StageIo::Cs(crate::native::ComputeIo {
                        threads: [64, 1, 1],
                        rsrc2: 0,
                    }),
                    code: words_to_bytes(words),
                };
                let p = crate::spill::build(&nat).expect("build b6 dwordxn ir");
                let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                    .expect("translate b6 dwordxn shader");
                let calls = count_spv_op_in_entry(&sh.spirv, op::FUNCTION_CALL);
                assert_eq!(
                    calls, 7,
                    "expected 7 vector helper calls (5 loads + 3 stores with RO CSE deduping identical x4 load, vs 26 scalar calls), got {calls}"
                );
                let helper_fns = count_spv_op(&sh.spirv, op::FUNCTION) - 1;
                assert_eq!(helper_fns, 6, "expected 3 RO load + 3 store vector helpers");
                validate_spirv(&sh.spirv).expect("self-validate b6 dwordxn spirv");
                run_spirv_val(&sh.spirv);
            });
        }
    }

    #[test]
    #[ignore]
    fn verify_wave20_gate1k_real_shaders() {
        crate::emit::set_host_max_wave(32);
        let bin_path = "/home/umceko/.cache/larp/cache/pipelines/created-shaders.bin";
        let data = std::fs::read(bin_path).expect("read created-shaders.bin");
        assert!(data.starts_with(b"VICPSHD1"));
        let val_14 = |words: &[u32]| -> Result<(), String> {
            let mut bytes = Vec::with_capacity(words.len() * 4);
            for &w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            let mut child = std::process::Command::new("/usr/bin/spirv-val")
                .args(["--target-env", "vulkan1.4"])
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .expect("spawn spirv-val");
            {
                use std::io::Write;
                child.stdin.as_mut().unwrap().write_all(&bytes).unwrap();
            }
            let out = child.wait_with_output().unwrap();
            if out.status.success() {
                Ok(())
            } else {
                Err(String::from_utf8_lossy(&out.stderr).into_owned())
            }
        };
        let inspect_images = |words: &[u32]| -> Vec<(String, u32, u32, u32)> {
            let mut ty_names: HashMap<u32, String> = HashMap::new();
            let mut out = Vec::new();
            let mut i = 5usize;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                let opc = (words[i] & 0xffff) as u16;
                if opc == op::TYPE_INT && wc >= 4 {
                    ty_names.insert(words[i + 1], if words[i + 3] == 0 { "uint".into() } else { "int".into() });
                } else if opc == op::TYPE_FLOAT && wc >= 3 {
                    ty_names.insert(words[i + 1], format!("f{}", words[i + 2]));
                } else if opc == op::TYPE_IMAGE && wc >= 9 {
                    let st = ty_names.get(&words[i + 2]).cloned().unwrap_or_else(|| format!("id({})", words[i + 2]));
                    out.push((st, words[i + 3], words[i + 4], words[i + 7]));
                }
                i += wc;
            }
            out
        };
        let targets = [0xbad01f53f53248e5u64, 0xfea2b7d3f17b504fu64];
        let mut found_targets = 0usize;
        let mut sweep_total = 0usize;
        let mut sweep_tr_ok = 0usize;
        let mut sweep_val_ok = 0usize;
        let mut sweep_val_errs: Vec<(u64, String)> = Vec::new();
        let mut depth_cmp_ok = 0usize;
        let mut off = 8usize;
        while off + 4 <= data.len() {
            let len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            if off + len > data.len() {
                break;
            }
            let slice = &data[off..off + len];
            off += len;
            let Ok(c) = Container::parse(slice) else {
                continue;
            };
            let h = u64::from_le_bytes(slice[4..12].try_into().unwrap());
            let hash_alt = by_hash::hash(&c);
            let matched = targets.iter().copied().find(|&t| t == h || t == hash_alt);
            if let Some(th) = matched {
                found_targets += 1;
                let sh = translate_spirv(slice).expect("translate target shader");
                let imgs = inspect_images(&sh.spirv);
                eprintln!("TARGET {:016x} images (sampled_ty, dim, depth, sampled): {:?}", th, imgs);
                val_14(&sh.spirv).unwrap_or_else(|e| panic!("spirv-val failed for {:016x}: {}", th, e));
                let mut child = std::process::Command::new("/usr/bin/spirv-dis")
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::piped())
                    .spawn()
                    .expect("spawn spirv-dis");
                {
                    use std::io::Write;
                    child.stdin.as_mut().unwrap().write_all(&sh.spirv_bytes()).unwrap();
                }
                let out = child.wait_with_output().unwrap();
                let dis = String::from_utf8_lossy(&out.stdout);
                let mut id_ty: HashMap<String, String> = HashMap::new();
                for line in dis.lines() {
                    let t = line.trim();
                    if t.contains("= OpTypeImage ") || t.contains("= OpLoad ") {
                        if let Some((lhs, rhs)) = t.split_once(" = ") {
                            id_ty.insert(lhs.trim().to_string(), rhs.to_string());
                        }
                    }
                    if t.contains("= OpTypeImage ") {
                        eprintln!("  DIS[{th:016x}]: {t}");
                    }
                    if t.starts_with("OpImageWrite ") || t.contains("= OpImageFetch ") || t.contains("= OpImageRead ") {
                        let toks: Vec<&str> = t.split_whitespace().collect();
                        let img_id = if t.starts_with("OpImageWrite ") { toks.get(1) } else { toks.get(4) };
                        let load_info = img_id.and_then(|id| id_ty.get(*id)).cloned().unwrap_or_default();
                        eprintln!("  OP [{th:016x}]: {t}  <-- {load_info}");
                    }
                }
            } else if sweep_total < 600 || depth_cmp_ok < 20 {
                if sweep_total < 600 {
                    sweep_total += 1;
                }
                if let Ok(sh) = translate_spirv(slice) {
                    let imgs = inspect_images(&sh.spirv);
                    let has_depth = imgs.iter().any(|(_, _, d, _)| *d == 1);
                    if sweep_total <= 600 || has_depth {
                        if sweep_total <= 600 {
                            sweep_tr_ok += 1;
                        }
                        match val_14(&sh.spirv) {
                            Ok(()) => {
                                if sweep_total <= 600 {
                                    sweep_val_ok += 1;
                                }
                                if has_depth {
                                    depth_cmp_ok += 1;
                                }
                            }
                            Err(e) => {
                                if sweep_val_errs.len() < 10 {
                                    sweep_val_errs.push((hash_alt, e));
                                }
                            }
                        }
                    }
                }
            }
        }
        eprintln!(
            "SWEEP total={} tr_ok={} val_ok={} val_errs={} depth_cmp_ok={}",
            sweep_total,
            sweep_tr_ok,
            sweep_val_ok,
            sweep_val_errs.len(),
            depth_cmp_ok
        );
        for (h, e) in &sweep_val_errs {
            eprintln!("VAL ERR {:016x}: {}", h, e);
        }
        assert_eq!(found_targets, 2, "both target shaders must be found");
        assert!(sweep_val_errs.is_empty(), "zero spirv-val regressions expected");
    }
}

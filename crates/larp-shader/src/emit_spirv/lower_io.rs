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

pub(super) fn declare_stage_io(ctx: &mut LowerCtx<'_>) -> Result<(), &'static str> {
    match ctx.native.stage {
        HwStage::Vs => {
            declare_vs_inputs(ctx);
            declare_vs_outputs(ctx);
        }
        HwStage::Ps => {
            ctx.b.add_exec_mode(exec_mode::ORIGIN_UPPER_LEFT, &[]);
            ctx.early_depth = early_depth(&ctx.native.io, &ctx.outputs) && !ctx.opts.quad_mask;
            if ctx.early_depth {
                ctx.b.add_exec_mode(exec_mode::EARLY_FRAGMENT_TESTS, &[]);
            }
            if ctx.ordered_views {
                ctx.b.require_cap(cap::FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT);
                ctx.b
                    .add_exec_mode(exec_mode::PIXEL_INTERLOCK_ORDERED_EXT, &[]);
            }
            declare_ps_inputs(ctx);
            declare_ps_outputs(ctx);
        }
        HwStage::Cs => {
            if let Some([x, y, z]) = ctx.host_threads() {
                ctx.b.add_exec_mode(exec_mode::LOCAL_SIZE, &[x, y, z]);
            }
            if ctx.opts.subgroup_uniform_cf {
                ctx.b
                    .require_ext("SPV_KHR_shader_subgroup_uniform_control_flow");
                ctx.b
                    .add_exec_mode(exec_mode::SUBGROUP_UNIFORM_CONTROL_FLOW_KHR, &[]);
            }
        }
        HwStage::Ms => {
            ctx.b.require_cap(cap::MESH_SHADING_EXT);
            if ctx.opts.subgroup_uniform_cf {
                ctx.b
                    .require_ext("SPV_KHR_shader_subgroup_uniform_control_flow");
                ctx.b
                    .add_exec_mode(exec_mode::SUBGROUP_UNIFORM_CONTROL_FLOW_KHR, &[]);
            }
        }
        _ => return Err("unsupported stage for SPIR-V I/O"),
    }
    if ctx.opts.maximal_reconvergence {
        ctx.b.require_ext("SPV_KHR_maximal_reconvergence");
        ctx.b
            .add_exec_mode(exec_mode::MAXIMALLY_RECONVERGES_KHR, &[]);
    }
    Ok(())
}

fn declare_vs_inputs(ctx: &mut LowerCtx<'_>) {
    let inputs = ctx.inputs.clone();
    for (idx, e) in inputs.iter().enumerate() {
        if e.kind != 0 {
            continue;
        }
        let val_ty = sig_val_ty(&mut ctx.b, e.comp, e.cols);
        let ptr_ty = ctx.b.ty_ptr(storage::INPUT, val_ty);
        let var = ctx.b.add_global_var(ptr_ty, storage::INPUT);
        let loc = e.row.unwrap_or(0);
        ctx.b.decorate(var, dec::LOCATION, &[loc]);
        if e.col != 0 {
            ctx.b.decorate(var, dec::COMPONENT, &[u32::from(e.col)]);
        }
        ctx.io_input_vars.insert(idx, var);
        ctx.input_semantics.push(sig_semantic(e, loc, false, var));
    }
}

fn declare_vs_outputs(ctx: &mut LowerCtx<'_>) {
    let outputs = ctx.outputs.clone();
    let clip_total: u32 = outputs
        .iter()
        .filter(|e| e.kind == 6)
        .map(|e| u32::from(e.cols))
        .sum();
    let cull_total: u32 = outputs
        .iter()
        .filter(|e| e.kind == 7)
        .map(|e| u32::from(e.cols))
        .sum();
    let clip_var = if clip_total > 0 {
        ctx.b.require_cap(cap::CLIP_DISTANCE);
        let f32_ty = ctx.b.ty_f32();
        let arr_ty = ctx.b.ty(TypeKey::Array(f32_ty, clip_total));
        Some(ctx.builtin_var(storage::OUTPUT, builtin::CLIP_DISTANCE, arr_ty))
    } else {
        None
    };
    let cull_var = if cull_total > 0 {
        ctx.b.require_cap(cap::CULL_DISTANCE);
        let f32_ty = ctx.b.ty_f32();
        let arr_ty = ctx.b.ty(TypeKey::Array(f32_ty, cull_total));
        Some(ctx.builtin_var(storage::OUTPUT, builtin::CULL_DISTANCE, arr_ty))
    } else {
        None
    };

    for (idx, e) in outputs.iter().enumerate() {
        let loc = e.row.unwrap_or(0);
        let var = match e.kind {
            3 => {
                let v4 = ctx.b.ty_vec(ScalarTy::F32, 4);
                let v = ctx.builtin_var(storage::OUTPUT, builtin::POSITION, v4);
                ctx.b.decorate(v, dec::INVARIANT, &[]);
                v
            }
            4 => {
                ctx.b.require_cap(cap::SHADER_LAYER);
                let i32_ty = ctx.b.ty_i32();
                ctx.builtin_var(storage::OUTPUT, builtin::LAYER, i32_ty)
            }
            5 => {
                ctx.b.require_cap(cap::SHADER_VIEWPORT_INDEX);
                let i32_ty = ctx.b.ty_i32();
                ctx.builtin_var(storage::OUTPUT, builtin::VIEWPORT_INDEX, i32_ty)
            }
            6 => clip_var.unwrap_or(0),
            7 => cull_var.unwrap_or(0),
            0 => {
                let val_ty = sig_val_ty(&mut ctx.b, e.comp, e.cols);
                let ptr_ty = ctx.b.ty_ptr(storage::OUTPUT, val_ty);
                let v = ctx.b.add_global_var(ptr_ty, storage::OUTPUT);
                ctx.b.decorate(v, dec::LOCATION, &[loc]);
                if e.col != 0 {
                    ctx.b.decorate(v, dec::COMPONENT, &[u32::from(e.col)]);
                }
                v
            }
            _ => continue,
        };
        ctx.io_output_vars.insert(idx, var);
        ctx.output_semantics.push(sig_semantic(e, loc, false, var));
    }
}

fn declare_ps_inputs(ctx: &mut LowerCtx<'_>) {
    let inputs = ctx.inputs.clone();
    for (idx, e) in inputs.iter().enumerate() {
        let loc = e.row.unwrap_or(0);
        let var = match e.kind {
            3 => {
                let v4 = ctx.b.ty_vec(ScalarTy::F32, 4);
                ctx.builtin_var(storage::INPUT, builtin::FRAG_COORD, v4)
            }
            4 => {
                ctx.b.require_cap(cap::SHADER_LAYER);
                let i32_ty = ctx.b.ty_i32();
                let v = ctx.builtin_var(storage::INPUT, builtin::LAYER, i32_ty);
                ctx.b.decorate(v, dec::FLAT, &[]);
                v
            }
            5 => {
                ctx.b.require_cap(cap::SHADER_VIEWPORT_INDEX);
                let i32_ty = ctx.b.ty_i32();
                let v = ctx.builtin_var(storage::INPUT, builtin::VIEWPORT_INDEX, i32_ty);
                ctx.b.decorate(v, dec::FLAT, &[]);
                v
            }
            10 => {
                ctx.b.require_cap(cap::GEOMETRY);
                let u32_ty = ctx.b.ty_u32();
                let v = ctx.builtin_var(storage::INPUT, builtin::PRIMITIVE_ID, u32_ty);
                ctx.b.decorate(v, dec::FLAT, &[]);
                v
            }
            12 => {
                ctx.b.require_cap(cap::SAMPLE_RATE_SHADING);
                let u32_ty = ctx.b.ty_u32();
                let v = ctx.builtin_var(storage::INPUT, builtin::SAMPLE_ID, u32_ty);
                ctx.b.decorate(v, dec::FLAT, &[]);
                v
            }
            13 => {
                let bool_ty = ctx.b.ty_bool();
                ctx.builtin_var(storage::INPUT, builtin::FRONT_FACING, bool_ty)
            }
            14 => {
                let u32_ty = ctx.b.ty_u32();
                let arr_ty = ctx.b.ty(TypeKey::Array(u32_ty, 1));
                ctx.builtin_var(storage::INPUT, builtin::SAMPLE_MASK, arr_ty)
            }
            0 => {
                let row_u8 = u8::try_from(loc).ok();
                let pv = row_u8.is_some_and(|r| is_per_vertex(ctx, r));
                let elem_ty = sig_val_ty(&mut ctx.b, e.comp, e.cols);
                let var_ty = if pv {
                    ctx.b.require_cap(cap::FRAGMENT_BARYCENTRIC_KHR);
                    ctx.b.ty(TypeKey::Array(elem_ty, 3))
                } else {
                    elem_ty
                };
                let ptr_ty = ctx.b.ty_ptr(storage::INPUT, var_ty);
                let v = ctx.b.add_global_var(ptr_ty, storage::INPUT);
                ctx.b.decorate(v, dec::LOCATION, &[loc]);
                if e.col != 0 {
                    ctx.b.decorate(v, dec::COMPONENT, &[u32::from(e.col)]);
                }
                if pv {
                    ctx.b.decorate(v, dec::PER_VERTEX_KHR, &[]);
                } else {
                    let mode = row_u8
                        .and_then(|r| inferred_ps_interp(ctx, r))
                        .unwrap_or(e.interp);
                    decorate_ps_interp(&mut ctx.b, v, mode, e.comp);
                }
                v
            }
            _ => continue,
        };
        ctx.io_input_vars.insert(idx, var);
        ctx.input_semantics.push(sig_semantic(e, loc, false, var));
    }
}

fn declare_ps_outputs(ctx: &mut LowerCtx<'_>) {
    let outputs = ctx.outputs.clone();
    for (idx, e) in outputs.iter().enumerate() {
        let loc = e.row.unwrap_or(0);
        let var = match e.kind {
            16 => {
                let val_ty = sig_val_ty(&mut ctx.b, e.comp, e.cols);
                let ptr_ty = ctx.b.ty_ptr(storage::OUTPUT, val_ty);
                let v = ctx.b.add_global_var(ptr_ty, storage::OUTPUT);
                ctx.b.decorate(v, dec::LOCATION, &[loc]);
                if e.col != 0 {
                    ctx.b.decorate(v, dec::COMPONENT, &[u32::from(e.col)]);
                }
                v
            }
            17 => {
                ctx.depth_mode = Some(exec_mode::DEPTH_REPLACING);
                ctx.b.add_exec_mode(exec_mode::DEPTH_REPLACING, &[]);
                let f32_ty = ctx.b.ty_f32();
                ctx.builtin_var(storage::OUTPUT, builtin::FRAG_DEPTH, f32_ty)
            }
            18 => {
                ctx.depth_mode = Some(exec_mode::DEPTH_GREATER);
                ctx.b.add_exec_mode(exec_mode::DEPTH_REPLACING, &[]);
                ctx.b.add_exec_mode(exec_mode::DEPTH_GREATER, &[]);
                let f32_ty = ctx.b.ty_f32();
                ctx.builtin_var(storage::OUTPUT, builtin::FRAG_DEPTH, f32_ty)
            }
            19 => {
                ctx.depth_mode = Some(exec_mode::DEPTH_LESS);
                ctx.b.add_exec_mode(exec_mode::DEPTH_REPLACING, &[]);
                ctx.b.add_exec_mode(exec_mode::DEPTH_LESS, &[]);
                let f32_ty = ctx.b.ty_f32();
                ctx.builtin_var(storage::OUTPUT, builtin::FRAG_DEPTH, f32_ty)
            }
            20 => {
                ctx.b.require_cap(cap::STENCIL_EXPORT_EXT);
                ctx.b
                    .add_exec_mode(exec_mode::STENCIL_REF_REPLACING_EXT, &[]);
                let u32_ty = ctx.b.ty_u32();
                ctx.builtin_var(storage::OUTPUT, builtin::FRAG_STENCIL_REF_EXT, u32_ty)
            }
            14 => {
                let u32_ty = ctx.b.ty_u32();
                let arr_ty = ctx.b.ty(TypeKey::Array(u32_ty, 1));
                ctx.builtin_var(storage::OUTPUT, builtin::SAMPLE_MASK, arr_ty)
            }
            _ => continue,
        };
        ctx.io_output_vars.insert(idx, var);
        ctx.output_semantics.push(sig_semantic(e, loc, false, var));
    }
}

pub(super) fn lower_input(ctx: &mut LowerCtx<'_>, input: Input) -> SVal {
    let entry = ctx.entry;
    match input {
        Input::VertexId => {
            ctx.b.require_cap(cap::DRAW_PARAMETERS);
            let u32_ty = ctx.b.ty_u32();
            let vi_var = ctx.builtin_var(storage::INPUT, builtin::VERTEX_INDEX, u32_ty);
            let bv_var = ctx.builtin_var(storage::INPUT, builtin::BASE_VERTEX, u32_ty);
            let vi = ctx.b.emit_res(entry, op::LOAD, u32_ty, &[vi_var]);
            let bv = ctx.b.emit_res(entry, op::LOAD, u32_ty, &[bv_var]);
            let id = ctx.b.emit_res(entry, op::I_SUB, u32_ty, &[vi, bv]);
            SVal::U32(id)
        }
        Input::InstanceId => {
            ctx.b.require_cap(cap::DRAW_PARAMETERS);
            let u32_ty = ctx.b.ty_u32();
            let ii_var = ctx.builtin_var(storage::INPUT, builtin::INSTANCE_INDEX, u32_ty);
            let bi_var = ctx.builtin_var(storage::INPUT, builtin::BASE_INSTANCE, u32_ty);
            let ii = ctx.b.emit_res(entry, op::LOAD, u32_ty, &[ii_var]);
            let bi = ctx.b.emit_res(entry, op::LOAD, u32_ty, &[bi_var]);
            let id = ctx.b.emit_res(entry, op::I_SUB, u32_ty, &[ii, bi]);
            SVal::U32(id)
        }
        Input::PrimitiveId => {
            if ctx.native.stage != HwStage::Ps {
                return SVal::Missing("the primitive id");
            }
            ctx.b.require_cap(cap::GEOMETRY);
            let u32_ty = ctx.b.ty_u32();
            let existed = ctx
                .builtin_vars
                .contains_key(&(storage::INPUT, builtin::PRIMITIVE_ID));
            let var = ctx.builtin_var(storage::INPUT, builtin::PRIMITIVE_ID, u32_ty);
            if !existed {
                ctx.b.decorate(var, dec::FLAT, &[]);
            }
            let val = ctx.b.emit_res(entry, op::LOAD, u32_ty, &[var]);
            SVal::U32(val)
        }
        Input::Attribute { row, channel } => {
            let Some((id, col)) = find_input(&ctx.inputs, row, channel) else {
                return SVal::Missing("a vertex input the signature lacks");
            };
            if ctx.inputs[id].half {
                return SVal::Missing("a 16-bit input");
            }
            match load_input_channel_u32(ctx, entry, id, col) {
                Ok(v) => SVal::U32(v),
                Err(why) => SVal::Missing(why),
            }
        }
        Input::Barycentric { kind, index } => load_barycentric_sval(ctx, entry, kind, index),
        Input::Position(c) => {
            if c > 3 {
                return SVal::Missing("a pixel position channel");
            }
            let v4 = ctx.b.ty_vec(ScalarTy::F32, 4);
            let f32_ty = ctx.b.ty_f32();
            let u32_ty = ctx.b.ty_u32();
            let var = ctx.builtin_var(storage::INPUT, builtin::FRAG_COORD, v4);
            let fc = ctx.b.emit_res(entry, op::LOAD, v4, &[var]);
            let comp = ctx
                .b
                .emit_res(entry, op::COMPOSITE_EXTRACT, f32_ty, &[fc, u32::from(c)]);
            let bits = ctx.b.emit_res(entry, op::BITCAST, u32_ty, &[comp]);
            SVal::U32(bits)
        }
        Input::FrontFace => {
            let bool_ty = ctx.b.ty_bool();
            let u32_ty = ctx.b.ty_u32();
            let var = ctx.builtin_var(storage::INPUT, builtin::FRONT_FACING, bool_ty);
            let ff = ctx.b.emit_res(entry, op::LOAD, bool_ty, &[var]);
            let one = ctx.b.const_u32(1);
            let zero = ctx.b.const_u32(0);
            let val = ctx.b.emit_res(entry, op::SELECT, u32_ty, &[ff, one, zero]);
            SVal::U32(val)
        }
        Input::Ancillary => {
            ctx.b.require_cap(cap::SAMPLE_RATE_SHADING);
            let u32_ty = ctx.b.ty_u32();
            let existed = ctx
                .builtin_vars
                .contains_key(&(storage::INPUT, builtin::SAMPLE_ID));
            let var = ctx.builtin_var(storage::INPUT, builtin::SAMPLE_ID, u32_ty);
            if !existed {
                ctx.b.decorate(var, dec::FLAT, &[]);
            }
            let sid = ctx.b.emit_res(entry, op::LOAD, u32_ty, &[var]);
            let c8 = ctx.b.const_u32(8);
            let shifted = ctx
                .b
                .emit_res(entry, op::SHIFT_LEFT_LOGICAL, u32_ty, &[sid, c8]);
            SVal::U32(shifted)
        }
        Input::SampleCoverage => {
            let u32_ty = ctx.b.ty_u32();
            let arr_ty = ctx.b.ty(TypeKey::Array(u32_ty, 1));
            let var = ctx.builtin_var(storage::INPUT, builtin::SAMPLE_MASK, arr_ty);
            let ptr_u32 = ctx.b.ty_ptr(storage::INPUT, u32_ty);
            let c0 = ctx.b.const_u32(0);
            let ptr = ctx.b.emit_res(entry, op::ACCESS_CHAIN, ptr_u32, &[var, c0]);
            let val = ctx.b.emit_res(entry, op::LOAD, u32_ty, &[ptr]);
            SVal::U32(val)
        }
        Input::FixedPosition | Input::LineStipple => SVal::Missing("a pixel system input"),
        Input::GroupId(c) => {
            let v3 = ctx.b.ty_vec(ScalarTy::U32, 3);
            let u32_ty = ctx.b.ty_u32();
            let var = ctx.builtin_var(storage::INPUT, builtin::WORKGROUP_ID, v3);
            let gid = ctx.b.emit_res(entry, op::LOAD, v3, &[var]);
            let comp = ctx
                .b
                .emit_res(entry, op::COMPOSITE_EXTRACT, u32_ty, &[gid, u32::from(c)]);
            if c == 0 && one_dimensional_cs(ctx) {
                let prev = ctx.cur;
                ctx.cur = entry;
                let base = ctx.host_word(RootType::Other(USER_GROUP_BASE), 0, 0);
                ctx.cur = prev;
                let sum = ctx.b.emit_res(entry, op::I_ADD, u32_ty, &[comp, base]);
                SVal::U32(sum)
            } else {
                SVal::U32(comp)
            }
        }
        Input::ThreadIdInGroup(c) => {
            let u32_ty = ctx.b.ty_u32();
            if ctx.flat_group() {
                let flat = ensure_flat_tid(ctx);
                let [tx, ty, _] = ctx.threads.unwrap_or([1, 1, 1]);
                let tx_c = ctx.b.const_u32(tx);
                let ty_c = ctx.b.const_u32(ty);
                let txy_c = ctx.b.const_u32(tx * ty);
                let res = match c {
                    0 => ctx.b.emit_res(entry, op::U_MOD, u32_ty, &[flat, tx_c]),
                    1 => {
                        let q = ctx.b.emit_res(entry, op::U_DIV, u32_ty, &[flat, tx_c]);
                        ctx.b.emit_res(entry, op::U_MOD, u32_ty, &[q, ty_c])
                    }
                    _ => ctx.b.emit_res(entry, op::U_DIV, u32_ty, &[flat, txy_c]),
                };
                SVal::U32(res)
            } else {
                let v3 = ctx.b.ty_vec(ScalarTy::U32, 3);
                let var = ctx.builtin_var(storage::INPUT, builtin::LOCAL_INVOCATION_ID, v3);
                let lid = ctx.b.emit_res(entry, op::LOAD, v3, &[var]);
                let comp =
                    ctx.b
                        .emit_res(entry, op::COMPOSITE_EXTRACT, u32_ty, &[lid, u32::from(c)]);
                SVal::U32(comp)
            }
        }
        Input::GroupInfo => SVal::Missing("the thread-group info SGPR"),
        Input::MeshGroup => {
            let v3 = ctx.b.ty_vec(ScalarTy::U32, 3);
            let u32_ty = ctx.b.ty_u32();
            let var = ctx.builtin_var(storage::INPUT, builtin::WORKGROUP_ID, v3);
            let gid = ctx.b.emit_res(entry, op::LOAD, v3, &[var]);
            let gx = ctx
                .b
                .emit_res(entry, op::COMPOSITE_EXTRACT, u32_ty, &[gid, 0]);
            let stride = ctx.b.const_u32(ctx.mesh_stride);
            let prod = ctx.b.emit_res(entry, op::I_MUL, u32_ty, &[gx, stride]);
            SVal::U32(prod)
        }
        Input::MergedWaveInfo => {
            let u32_ty = ctx.b.ty_u32();
            let flat = ensure_flat_tid(ctx);
            let wave = ctx
                .wave_size
                .unwrap_or(if ctx.native.wave64 { 64 } else { 32 });
            let shift = ctx.b.const_u32(wave.trailing_zeros());
            let w = ctx
                .b
                .emit_res(entry, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[flat, shift]);
            let c24 = ctx.b.const_u32(24);
            let res = ctx
                .b
                .emit_res(entry, op::SHIFT_LEFT_LOGICAL, u32_ty, &[w, c24]);
            SVal::U32(res)
        }
    }
}

pub(super) fn lower_interp(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    site: Site,
) -> Result<(), &'static str> {
    let interp = ctx
        .interps
        .get(&site)
        .copied()
        .or_else(|| {
            ctx.io.interps.iter().find_map(|(_, i)| match i {
                Interp::Interpolated { first, .. } if first.contains(&site) => Some(i),
                _ => None,
            })
        })
        .ok_or("the first half of an interpolation")?;

    let name = inst.name();
    let (dst, src) = match &inst.fields {
        Fields::Vintrp { dst, src, .. } => (*dst, Some(*src)),
        Fields::Valu(v) => {
            if v.abs != 0 || v.neg != 0 {
                return Err("interpolation operand modifiers");
            }
            (v.dst.ok_or("an interpolation")?, v.src.get(1).copied())
        }
        _ => return Err("an interpolation"),
    };
    let Operand::Vector { reg, .. } = dst else {
        return Err("an interpolation");
    };

    let mut add = None;
    let (attribute, eval) = match *interp {
        Interp::Interpolated {
            attribute,
            barycentric,
            ..
        } => {
            let mode = interp_mode(barycentric).ok_or("pull-model interpolation")?;
            let eval = if is_per_vertex(ctx, attribute.row) {
                let i_bits = match load_barycentric_sval(ctx, ctx.cur, barycentric, 0) {
                    SVal::U32(v) => v,
                    SVal::Missing(why) => return Err(why),
                    SVal::Bool(_) => return Err("unexpected bool barycentric"),
                };
                let j_bits = match load_barycentric_sval(ctx, ctx.cur, barycentric, 1) {
                    SVal::U32(v) => v,
                    SVal::Missing(why) => return Err(why),
                    SVal::Bool(_) => return Err("unexpected bool barycentric"),
                };
                let i_f = ctx.as_f32(i_bits);
                let j_f = ctx.as_f32(j_bits);
                InterpEval::Weights {
                    p0: true,
                    i: Some(i_f),
                    j: Some(j_f),
                }
            } else {
                InterpEval::Mode(mode)
            };
            (attribute, eval)
        }
        Interp::Vertex {
            attribute,
            vertex: 2,
        } => (attribute, InterpEval::Mode(1)),
        Interp::Vertex { attribute, vertex } if is_interpolated(ctx, attribute.row) => {
            let one = Some(ctx.b.const_f32(1.0f32.to_bits()));
            let (i, j) = if vertex == 0 {
                (one, None)
            } else {
                (None, one)
            };
            (attribute, InterpEval::Weights { p0: false, i, j })
        }
        Interp::Vertex { .. } => return Err("a non-provoking vertex value"),
        Interp::Weighted { attribute } if name.starts_with("v_interp_p1") => {
            let i = eval_float_operand(ctx, inst, src)?;
            (
                attribute,
                InterpEval::Weights {
                    p0: true,
                    i: Some(i),
                    j: None,
                },
            )
        }
        Interp::Weighted { attribute } => {
            let old = match &inst.fields {
                Fields::Valu(v) => v.src.get(2).copied(),
                _ => Some(dst),
            };
            add = Some(eval_float_operand(ctx, inst, old)?);
            let j = eval_float_operand(ctx, inst, src)?;
            (
                attribute,
                InterpEval::Weights {
                    p0: false,
                    i: None,
                    j: Some(j),
                },
            )
        }
    };

    let packing = match &ctx.native.io {
        StageIo::Ps { inputs, .. } => inputs
            .iter()
            .find(|i| i.row == attribute.row && i.fp16)
            .map(|i| {
                let packs = if i.pack2 {
                    input_packs(&ctx.native.io, &ctx.inputs)
                } else {
                    Vec::new()
                };
                (i.pack2, packs)
            }),
        _ => None,
    };
    let f16 = name.ends_with("_f16");

    let x = match packing {
        None if f16 || attribute.high => return Err("a 16-bit read of a 32-bit input"),
        None => {
            let f = eval_channel_with_add(ctx, attribute.row, attribute.channel, eval, add)?;
            ctx.as_u32(f)
        }
        Some((pack2, packs)) => {
            let h = 2 * attribute.channel + u8::from(attribute.high);
            if name == "v_interp_p1ll_f16" {
                let src_rc = resolve_packed_input(&ctx.inputs, &packs, pack2, attribute.row, h)
                    .ok_or("a packed input half no element holds")?;
                let f = eval_channel_with_add(ctx, src_rc.0, src_rc.1, eval, add)?;
                ctx.as_u32(f)
            } else if f16 {
                let src_rc = resolve_packed_input(&ctx.inputs, &packs, pack2, attribute.row, h)
                    .ok_or("a packed input half no element holds")?;
                let f = eval_channel_with_add(ctx, src_rc.0, src_rc.1, eval, add)?;
                let lo = super::lower_alu::f16_narrow(ctx, f);
                merge_low_half(ctx, inst, reg, lo)
            } else if matches!(eval, InterpEval::Mode(1)) {
                let h0 = 2 * attribute.channel;
                let lo = match resolve_packed_input(&ctx.inputs, &packs, pack2, attribute.row, h0) {
                    Some((r, ch)) => {
                        let f = eval_channel_with_add(ctx, r, ch, eval, add)?;
                        super::lower_alu::f16_narrow(ctx, f)
                    }
                    None => ctx.b.const_u32(0),
                };
                let hi =
                    match resolve_packed_input(&ctx.inputs, &packs, pack2, attribute.row, h0 + 1) {
                        Some((r, ch)) => {
                            let f = eval_channel_with_add(ctx, r, ch, eval, add)?;
                            super::lower_alu::f16_narrow(ctx, f)
                        }
                        None => ctx.b.const_u32(0),
                    };
                let u32_ty = ctx.b.ty_u32();
                let c16 = ctx.b.const_u32(16);
                let hi_sh = ctx
                    .b
                    .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u32_ty, &[hi, c16]);
                ctx.b
                    .emit_res(ctx.cur, op::BITWISE_OR, u32_ty, &[lo, hi_sh])
            } else {
                return Err("32-bit interpolation of a 16-bit input");
            }
        }
    };

    ctx.write(inst, Reg::V(reg), SVal::U32(x));
    Ok(())
}

pub(super) fn lower_export(
    ctx: &mut LowerCtx<'_>,
    _inst: &Inst,
    exp: &Export,
    guard: Option<SpvId>,
) -> Result<(), &'static str> {
    if exp.compressed {
        return Err("a compressed export");
    }
    let mesh = ctx.native.stage == HwStage::Ms;
    if let Some(g) = guard
        && !mesh
    {
        let (b, i) = exp.site;
        let before_done = (i + 1..ctx.p.blocks[b].insts.len()).any(|k| {
            ctx.exports.get(&(b, k)).is_some_and(|d| d.done)
                && ctx.st.guards[b][k] == ctx.st.guards[b][i]
        });
        if !(ctx.native.stage == HwStage::Ps && (exp.done || before_done)) {
            return Err("a conditional export");
        }
        let bool_ty = ctx.b.ty_bool();
        let kill = ctx.b.emit_res(ctx.cur, op::LOGICAL_NOT, bool_ty, &[g]);
        emit_demote_if(ctx, kill);
    }

    if mesh
        && matches!(
            exp.target,
            Target::Primitive | Target::PrimitiveParam { .. }
        )
    {
        return Err("mesh primitive export must be handled by lower_mesh");
    }

    match exp.target {
        Target::Null | Target::Unread => Ok(()),
        Target::Color(n) => {
            let Some(id) = ctx
                .outputs
                .iter()
                .position(|o| o.kind == 16 && o.row == Some(u32::from(n)))
            else {
                return Ok(());
            };
            let cols = ctx.outputs[id].cols;
            if (2..=4).contains(&cols)
                && exp.values[..usize::from(cols)].iter().all(Option::is_some)
            {
                let mut bits = Vec::with_capacity(usize::from(cols));
                for &val in &exp.values[..usize::from(cols)] {
                    bits.push(ctx.u32_of(val.expect("checked"))?);
                }
                return store_output_vector(ctx, id, &bits);
            }
            for ch in 0..4u8 {
                let Some(val) = exp.values[usize::from(ch)] else {
                    continue;
                };
                if ch < cols {
                    let bits = ctx.u32_of(val)?;
                    store_output_channel(ctx, id, ch, bits)?;
                }
            }
            Ok(())
        }
        Target::Depth => {
            if let Some(val) = exp.values[0]
                && let Some(id) = ctx
                    .outputs
                    .iter()
                    .position(|o| matches!(o.kind, 17 | 18 | 19))
            {
                let bits = ctx.u32_of(val)?;
                store_output_channel(ctx, id, 0, bits)?;
            }
            if let Some(val) = exp.values[1]
                && let Some(id) = ctx.outputs.iter().position(|o| o.kind == 20)
            {
                let bits = ctx.u32_of(val)?;
                store_output_channel(ctx, id, 0, bits)?;
            }
            if let Some(val) = exp.values[2]
                && let Some(id) = ctx.outputs.iter().position(|o| o.kind == 14)
            {
                let bits = ctx.u32_of(val)?;
                store_output_channel(ctx, id, 0, bits)?;
            }
            Ok(())
        }
        Target::Position(0) => {
            let Some(id) = ctx.outputs.iter().position(|o| o.kind == 3) else {
                return Ok(());
            };
            // Negative viewport height in Vulkan handles Y flip; NDC Z [0, 1] is unchanged.
            if let [Some(v0), Some(v1), Some(v2), Some(v3)] = exp.values {
                let bits = [
                    ctx.u32_of(v0)?,
                    ctx.u32_of(v1)?,
                    ctx.u32_of(v2)?,
                    ctx.u32_of(v3)?,
                ];
                return store_output_vector(ctx, id, &bits);
            }
            for ch in 0..4u8 {
                let Some(val) = exp.values[usize::from(ch)] else {
                    continue;
                };
                let bits = ctx.u32_of(val)?;
                store_output_channel(ctx, id, ch, bits)?;
            }
            Ok(())
        }
        Target::Position(n @ 1..=2) => {
            if ctx.outputs.iter().any(|o| matches!(o.kind, 4 | 5)) {
                return Err("render-target or viewport index exports");
            }
            let mut dists: Vec<usize> = (0..ctx.outputs.len())
                .filter(|&i| matches!(ctx.outputs[i].kind, 6 | 7))
                .collect();
            dists.sort_by_key(|&i| (ctx.outputs[i].kind, ctx.outputs[i].index));
            let flat: Vec<(usize, u8)> = dists
                .iter()
                .flat_map(|&i| (0..ctx.outputs[i].cols).map(move |c| (i, c)))
                .collect();
            for ch in 0..4u8 {
                let Some(val) = exp.values[usize::from(ch)] else {
                    continue;
                };
                let k = usize::from(n - 1) * 4 + usize::from(ch);
                let Some(&(id, col)) = flat.get(k) else {
                    continue;
                };
                let bits = ctx.u32_of(val)?;
                store_clip_cull_channel(ctx, id, col, bits)?;
            }
            Ok(())
        }
        Target::Position(_) => Err("clip, cull or point-size exports"),
        Target::Param { usage: _, row } => {
            let halves_map = half_outputs(&ctx.native.io, &ctx.outputs);
            if let Some(&(pack2, _)) = halves_map.get(&row) {
                let packs: Vec<(u8, Option<u8>)> = halves_map
                    .iter()
                    .filter(|(_, h)| h.0)
                    .map(|(&r, h)| (r, h.1))
                    .collect();
                for ch in 0..4u8 {
                    let Some(val) = exp.values[usize::from(ch)] else {
                        continue;
                    };
                    let bits = ctx.u32_of(val)?;
                    for high in [false, true] {
                        let h = 2 * ch + u8::from(high);
                        let src = if pack2 {
                            packed_half(&ctx.outputs, &packs, row, h)
                        } else {
                            (!high).then_some((row, ch))
                        };
                        let Some((r, c)) = src else {
                            continue;
                        };
                        let Some(id) = ctx
                            .outputs
                            .iter()
                            .position(|o| {
                                o.kind == 0
                                    && o.row == Some(u32::from(r))
                                    && c >= o.col
                                    && c < o.col + o.cols
                            })
                            .or_else(|| {
                                ctx.outputs.iter().position(|o| {
                                    matches!(o.kind, 6 | 7)
                                        && o.row == Some(u32::from(r))
                                        && c >= o.col
                                        && c < o.col + o.cols
                                })
                            }) else {
                            continue;
                        };
                        let col = c - ctx.outputs[id].col;
                        let f = f16_half_to_f32(ctx, bits, high);
                        let f_bits = ctx.as_u32(f);
                        store_output_channel(ctx, id, col, f_bits)?;
                    }
                }
                return Ok(());
            }

            let mut writes: Vec<(usize, u8, crate::ir::Value)> = Vec::new();
            for ch in 0..4u8 {
                let Some(val) = exp.values[usize::from(ch)] else {
                    continue;
                };
                let Some(id) = ctx
                    .outputs
                    .iter()
                    .position(|o| {
                        o.kind == 0
                            && o.row == Some(u32::from(row))
                            && ch >= o.col
                            && ch < o.col + o.cols
                    })
                    .or_else(|| {
                        ctx.outputs.iter().position(|o| {
                            matches!(o.kind, 6 | 7)
                                && o.row == Some(u32::from(row))
                                && ch >= o.col
                                && ch < o.col + o.cols
                        })
                    }) else {
                    continue;
                };
                if ctx.outputs[id].half {
                    return Err("a 16-bit output the stage data does not mark");
                }
                let col = ch - ctx.outputs[id].col;
                writes.push((id, col, val));
            }
            let mut i = 0;
            while i < writes.len() {
                let (id, col, val) = writes[i];
                let cols = ctx.outputs[id].cols;
                if ctx.outputs[id].kind == 0 && (2..=4).contains(&cols) {
                    let n = usize::from(cols);
                    if i + n <= writes.len()
                        && (0..n).all(|k| writes[i + k].0 == id && writes[i + k].1 == k as u8)
                    {
                        let mut bits = Vec::with_capacity(n);
                        for &(_, _, v) in &writes[i..i + n] {
                            bits.push(ctx.u32_of(v)?);
                        }
                        store_output_vector(ctx, id, &bits)?;
                        i += n;
                        continue;
                    }
                }
                let bits = ctx.u32_of(val)?;
                store_output_channel(ctx, id, col, bits)?;
                i += 1;
            }
            Ok(())
        }
        Target::Primitive | Target::PrimitiveParam { .. } => Err("a primitive export"),
    }
}

pub(super) fn emit_quad_mask_kill(ctx: &mut LowerCtx<'_>, mask: SpvId) {
    let v4 = ctx.b.ty_vec(ScalarTy::F32, 4);
    let f32_ty = ctx.b.ty_f32();
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let fc_var = ctx.builtin_var(storage::INPUT, builtin::FRAG_COORD, v4);
    let fc = ctx.b.emit_res(ctx.cur, op::LOAD, v4, &[fc_var]);
    let fx = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[fc, 0]);
    let fy = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[fc, 1]);
    let ix = ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_U, u32_ty, &[fx]);
    let iy = ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_U, u32_ty, &[fy]);
    let one = ctx.b.const_u32(1);
    let zero = ctx.b.const_u32(0);
    let px = ctx.b.emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[ix, one]);
    let py = ctx.b.emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[iy, one]);
    let py_sh = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u32_ty, &[py, one]);
    let bit = ctx
        .b
        .emit_res(ctx.cur, op::BITWISE_OR, u32_ty, &[px, py_sh]);
    let shifted = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[mask, bit]);
    let keep = ctx
        .b
        .emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[shifted, one]);
    let kill = ctx.b.emit_res(ctx.cur, op::I_EQUAL, bool_ty, &[keep, zero]);
    emit_demote_if(ctx, kill);
}

pub fn rect_list_gs_for_spirv(
    vs: &super::SpirvShader,
    _ps: Option<&super::SpirvShader>,
) -> Result<Vec<u32>, ShaderError> {
    rect_list_gs_spirv(&vs.output_semantics)
}

pub fn rect_list_gs_spirv(outputs: &[IoSemantic]) -> Result<Vec<u32>, ShaderError> {
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    if outputs.iter().any(|e| matches!(e.kind, 4 | 5)) {
        return Err(unsupported(
            "a rectangle list with SV_RenderTargetArrayIndex or SV_ViewportArrayIndex",
        ));
    }
    let mut merged: Vec<IoSemantic> = Vec::with_capacity(outputs.len());
    for e in outputs {
        if matches!(e.kind, 6 | 7)
            && let Some(prev) = merged.iter_mut().find(|m| m.kind == e.kind)
        {
            prev.cols = prev.cols.saturating_add(e.cols);
            continue;
        }
        merged.push(e.clone());
    }
    let outputs = &merged;
    let Some(pos_idx) = outputs
        .iter()
        .position(|e| e.kind == 3 && e.comp == 9 && e.cols == 4)
    else {
        return Err(unsupported(
            "a rectangle list without a four-component position",
        ));
    };
    let scalars: u32 = outputs.iter().map(|e| u32::from(e.cols)).sum();
    if scalars * RECT_VERTICES > RECT_MAX_SCALARS {
        return Err(unsupported(
            "a rectangle list with more output components than a geometry shader emits",
        ));
    }

    let mut b = SpvBuilder::new_logical(exec_model::GEOMETRY);
    b.require_cap(cap::GEOMETRY);
    b.add_exec_mode(exec_mode::TRIANGLES, &[]);
    b.add_exec_mode(exec_mode::INVOCATIONS, &[1]);
    b.add_exec_mode(exec_mode::OUTPUT_TRIANGLE_STRIP, &[]);
    b.add_exec_mode(exec_mode::OUTPUT_VERTICES, &[RECT_VERTICES]);

    let entry = b.new_block();
    let f32_ty = b.ty_f32();
    let u32_ty = b.ty_u32();
    let bool_ty = b.ty_bool();

    let mut in_vars = Vec::with_capacity(outputs.len());
    let mut out_vars = Vec::with_capacity(outputs.len());
    let mut elem_tys = Vec::with_capacity(outputs.len());

    let elem_scalar = |e: &IoSemantic| match e.kind {
        6 | 7 => ScalarTy::F32,
        4 | 5 => ScalarTy::I32,
        _ => sig_scalar_ty(e.comp),
    };

    for e in outputs {
        let is_dist = matches!(e.kind, 6 | 7);
        if e.kind == 6 {
            b.require_cap(cap::CLIP_DISTANCE);
        } else if e.kind == 7 {
            b.require_cap(cap::CULL_DISTANCE);
        } else if e.kind == 5 {
            b.require_cap(CAP_MULTI_VIEWPORT);
        }
        let val_ty = if is_dist {
            b.ty(TypeKey::Array(f32_ty, u32::from(e.cols.max(1))))
        } else if matches!(e.kind, 4 | 5) {
            b.ty_i32()
        } else {
            sig_val_ty(&mut b, e.comp, e.cols)
        };
        let in_arr_ty = b.ty(TypeKey::Array(val_ty, 3));
        let in_ptr_ty = b.ty_ptr(storage::INPUT, in_arr_ty);
        let out_ptr_ty = b.ty_ptr(storage::OUTPUT, val_ty);
        let in_var = b.add_global_var(in_ptr_ty, storage::INPUT);
        let out_var = b.add_global_var(out_ptr_ty, storage::OUTPUT);

        match e.kind {
            3 => {
                b.decorate(in_var, dec::BUILTIN, &[builtin::POSITION]);
                b.decorate(out_var, dec::BUILTIN, &[builtin::POSITION]);
            }
            4 => {
                b.decorate(in_var, dec::BUILTIN, &[builtin::LAYER]);
                b.decorate(out_var, dec::BUILTIN, &[builtin::LAYER]);
            }
            5 => {
                b.decorate(in_var, dec::BUILTIN, &[builtin::VIEWPORT_INDEX]);
                b.decorate(out_var, dec::BUILTIN, &[builtin::VIEWPORT_INDEX]);
            }
            6 => {
                b.decorate(in_var, dec::BUILTIN, &[builtin::CLIP_DISTANCE]);
                b.decorate(out_var, dec::BUILTIN, &[builtin::CLIP_DISTANCE]);
            }
            7 => {
                b.decorate(in_var, dec::BUILTIN, &[builtin::CULL_DISTANCE]);
                b.decorate(out_var, dec::BUILTIN, &[builtin::CULL_DISTANCE]);
            }
            10 => {
                b.decorate(in_var, dec::BUILTIN, &[builtin::PRIMITIVE_ID]);
                b.decorate(out_var, dec::BUILTIN, &[builtin::PRIMITIVE_ID]);
            }
            _ => {
                b.decorate(in_var, dec::LOCATION, &[e.location]);
                b.decorate(out_var, dec::LOCATION, &[e.location]);
                if e.component != 0 {
                    b.decorate(in_var, dec::COMPONENT, &[u32::from(e.component)]);
                    b.decorate(out_var, dec::COMPONENT, &[u32::from(e.component)]);
                }
            }
        }
        in_vars.push(in_var);
        out_vars.push(out_var);
        elem_tys.push(val_ty);
    }

    let forward_prim_id = !outputs.iter().any(|e| e.kind == 10);
    let prim_pair = if forward_prim_id {
        let in_ptr = b.ty_ptr(storage::INPUT, u32_ty);
        let out_ptr = b.ty_ptr(storage::OUTPUT, u32_ty);
        let in_p = b.add_global_var(in_ptr, storage::INPUT);
        let out_p = b.add_global_var(out_ptr, storage::OUTPUT);
        b.decorate(in_p, dec::BUILTIN, &[builtin::PRIMITIVE_ID]);
        b.decorate(out_p, dec::BUILTIN, &[builtin::PRIMITIVE_ID]);
        let pid = b.emit_res(entry, op::LOAD, u32_ty, &[in_p]);
        Some((out_p, pid))
    } else {
        None
    };

    let mut corners: Vec<Vec<[SpvId; 3]>> = Vec::with_capacity(outputs.len());
    for (id, e) in outputs.iter().enumerate() {
        let scalar = elem_scalar(e);
        let scalar_id = b.ty(TypeKey::Scalar(scalar));
        let val_ty = elem_tys[id];
        let elem_ptr_ty = b.ty_ptr(storage::INPUT, val_ty);
        let mut loaded_verts = [0u32; 3];
        for v in 0..3u32 {
            let vi = b.const_u32(v);
            let ptr = b.emit_res(entry, op::ACCESS_CHAIN, elem_ptr_ty, &[in_vars[id], vi]);
            loaded_verts[v as usize] = b.emit_res(entry, op::LOAD, val_ty, &[ptr]);
        }
        let mut columns = Vec::with_capacity(usize::from(e.cols));
        for col in 0..e.cols {
            let mut per_v = [0u32; 3];
            for v in 0..3usize {
                per_v[v] = if e.cols == 1 && !matches!(e.kind, 6 | 7) {
                    loaded_verts[v]
                } else {
                    b.emit_res(
                        entry,
                        op::COMPOSITE_EXTRACT,
                        scalar_id,
                        &[loaded_verts[v], u32::from(col)],
                    )
                };
            }
            columns.push(per_v);
        }
        corners.push(columns);
    }

    let (x, y, w) = (
        corners[pos_idx][0],
        corners[pos_idx][1],
        corners[pos_idx][3],
    );
    let zero_f = b.const_f32(0);
    let mut plain = b.emit_res(entry, op::F_ORD_GREATER_THAN, bool_ty, &[w[0], zero_f]);
    for &other in &w[1..] {
        let eq = b.emit_res(entry, op::F_ORD_EQUAL, bool_ty, &[other, w[0]]);
        plain = b.emit_res(entry, op::LOGICAL_AND, bool_ty, &[plain, eq]);
    }
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let sx = b.emit_res(entry, op::F_ORD_EQUAL, bool_ty, &[x[i], x[j]]);
        let sy = b.emit_res(entry, op::F_ORD_EQUAL, bool_ty, &[y[i], y[j]]);
        let together = b.emit_res(entry, op::LOGICAL_AND, bool_ty, &[sx, sy]);
        let apart = b.emit_res(entry, op::LOGICAL_NOT, bool_ty, &[together]);
        plain = b.emit_res(entry, op::LOGICAL_AND, bool_ty, &[plain, apart]);
    }

    let mut corner = Vec::with_capacity(3);
    for i in 0..3 {
        let (a, c) = ((i + 1) % 3, (i + 2) % 3);
        let xa = b.emit_res(entry, op::F_ORD_EQUAL, bool_ty, &[x[i], x[a]]);
        let yc = b.emit_res(entry, op::F_ORD_EQUAL, bool_ty, &[y[i], y[c]]);
        let xc = b.emit_res(entry, op::F_ORD_EQUAL, bool_ty, &[x[i], x[c]]);
        let ya = b.emit_res(entry, op::F_ORD_EQUAL, bool_ty, &[y[i], y[a]]);
        let one = b.emit_res(entry, op::LOGICAL_AND, bool_ty, &[xa, yc]);
        let other = b.emit_res(entry, op::LOGICAL_AND, bool_ty, &[xc, ya]);
        let shares = b.emit_res(entry, op::LOGICAL_OR, bool_ty, &[one, other]);
        let mut here = b.emit_res(entry, op::LOGICAL_AND, bool_ty, &[shares, plain]);
        for &found in &corner {
            let earlier = b.emit_res(entry, op::LOGICAL_NOT, bool_ty, &[found]);
            here = b.emit_res(entry, op::LOGICAL_AND, bool_ty, &[here, earlier]);
        }
        corner.push(here);
    }

    let mut emitted: Vec<Vec<[SpvId; 6]>> = Vec::with_capacity(outputs.len());
    for (id, columns) in corners.iter().enumerate() {
        let scalar = elem_scalar(&outputs[id]);
        let is_float = scalar == ScalarTy::F32;
        let scalar_id = b.ty(TypeKey::Scalar(scalar));
        let mut out_cols = Vec::with_capacity(columns.len());
        for &[p0, p1, p2] in columns {
            let mut fourth = p0;
            if is_float {
                for (k, (a, c, at)) in [(p1, p2, p0), (p2, p0, p1), (p0, p1, p2)]
                    .into_iter()
                    .enumerate()
                {
                    let sum = b.emit_res(entry, op::F_ADD, f32_ty, &[a, c]);
                    let opp = b.emit_res(entry, op::F_SUB, f32_ty, &[sum, at]);
                    fourth = b.emit_res(entry, op::SELECT, f32_ty, &[corner[k], opp, fourth]);
                }
            }
            let third = b.emit_res(entry, op::SELECT, scalar_id, &[corner[0], fourth, p2]);
            let fifth = b.emit_res(entry, op::SELECT, scalar_id, &[corner[1], p2, fourth]);
            let sixth0 = b.emit_res(entry, op::SELECT, scalar_id, &[corner[0], p2, p1]);
            let sixth = b.emit_res(entry, op::SELECT, scalar_id, &[corner[1], fourth, sixth0]);
            out_cols.push([p0, p1, third, p0, fifth, sixth]);
        }
        emitted.push(out_cols);
    }

    for vertex in 0..RECT_VERTICES as usize {
        for (id, columns) in emitted.iter().enumerate() {
            let val = if outputs[id].cols == 1 && !matches!(outputs[id].kind, 6 | 7) {
                columns[0][vertex]
            } else {
                let comps: Vec<SpvId> = columns.iter().map(|c| c[vertex]).collect();
                b.emit_res(entry, op::COMPOSITE_CONSTRUCT, elem_tys[id], &comps)
            };
            b.emit(entry, op::STORE, &[out_vars[id], val]);
        }
        if let Some((out_p, pid)) = prim_pair {
            b.emit(entry, op::STORE, &[out_p, pid]);
        }
        b.emit(entry, op::EMIT_VERTEX, &[]);
        if vertex == 2 || vertex == 5 {
            b.emit(entry, op::END_PRIMITIVE, &[]);
        }
    }

    b.terminate_return(entry);
    let (words, _) = b.finish(&[entry]);
    Ok(words)
}

pub fn link_stage_io(
    vs_or_ms_spv: &[u32],
    vs_outputs: &[IoSemantic],
    ps_spv: &[u32],
    ps_inputs: &[IoSemantic],
) -> Result<Option<Vec<u32>>, ShaderError> {
    let _ = vs_or_ms_spv;
    if ps_spv.len() < 5 || ps_spv[0] != SPIRV_MAGIC {
        return Err(ShaderError::Malformed("invalid SPIR-V header"));
    }

    let mut patches: HashMap<u32, (u32, u8, bool)> = HashMap::new();
    let mut needs_mesh_ext = false;
    if ps_inputs.is_empty() {
        collect_replaced_ps_patches(vs_outputs, ps_spv, &mut patches, &mut needs_mesh_ext)?;
    } else {
        for ps_in in ps_inputs {
            if ps_in.kind != 0 || ps_in.var_id == 0 {
                continue;
            }
            let Some(vs_out) = vs_outputs.iter().find(|o| {
                o.kind == 0 && o.index == ps_in.index && o.name.eq_ignore_ascii_case(&ps_in.name)
            }) else {
                continue;
            };
            if ps_in.location != vs_out.location
                || ps_in.component != vs_out.component
                || ps_in.per_primitive != vs_out.per_primitive
            {
                if vs_out.per_primitive && !ps_in.per_primitive {
                    needs_mesh_ext = true;
                }
                patches.insert(
                    ps_in.var_id,
                    (vs_out.location, vs_out.component, vs_out.per_primitive),
                );
            }
        }
    }
    if patches.is_empty() {
        return Ok(None);
    }

    let mesh_ext_words = encode_str("SPV_EXT_mesh_shader");
    let mut has_mesh_cap = false;
    let mut has_mesh_ext = false;
    let mut pc = 5usize;
    while pc < ps_spv.len() {
        let w = ps_spv[pc];
        let wc = (w >> 16) as usize;
        let opc = (w & 0xFFFF) as u16;
        if wc == 0 || pc + wc > ps_spv.len() {
            return Err(ShaderError::Malformed("truncated SPIR-V instruction"));
        }
        if opc == op::CAPABILITY && wc >= 2 && ps_spv[pc + 1] == cap::MESH_SHADING_EXT {
            has_mesh_cap = true;
        } else if opc == op::EXTENSION && ps_spv[pc + 1..pc + wc] == mesh_ext_words[..] {
            has_mesh_ext = true;
        }
        pc += wc;
    }

    let mut out = Vec::with_capacity(ps_spv.len() + patches.len() * 8 + 8);
    out.extend_from_slice(&ps_spv[..5]);

    let mut inserted_mesh_cap = !needs_mesh_ext || has_mesh_cap;
    let mut inserted_mesh_ext = !needs_mesh_ext || has_mesh_ext;
    let mut inserted_missing_decs = false;

    let mut loc_seen: HashMap<u32, bool> = HashMap::new();
    let mut comp_seen: HashMap<u32, bool> = HashMap::new();
    let mut prim_seen: HashMap<u32, bool> = HashMap::new();

    let mut pc = 5usize;
    while pc < ps_spv.len() {
        let w = ps_spv[pc];
        let wc = (w >> 16) as usize;
        let opc = (w & 0xFFFF) as u16;
        let inst = &ps_spv[pc..pc + wc];

        if !inserted_mesh_cap && opc != op::CAPABILITY {
            out.push((2u32 << 16) | u32::from(op::CAPABILITY));
            out.push(cap::MESH_SHADING_EXT);
            inserted_mesh_cap = true;
        }
        if !inserted_mesh_ext && opc != op::CAPABILITY && opc != op::EXTENSION {
            let len = (1 + mesh_ext_words.len()) as u32;
            out.push((len << 16) | u32::from(op::EXTENSION));
            out.extend_from_slice(&mesh_ext_words);
            inserted_mesh_ext = true;
        }
        if !inserted_missing_decs && !is_pre_global_opcode(opc) {
            emit_missing_link_decs(&mut out, &patches, &loc_seen, &comp_seen, &prim_seen);
            inserted_missing_decs = true;
        }

        if opc == op::DECORATE
            && wc >= 3
            && let Some(&(new_loc, new_comp, new_prim)) = patches.get(&inst[1])
        {
            match inst[2] {
                dec::LOCATION if wc >= 4 => {
                    out.push(inst[0]);
                    out.push(inst[1]);
                    out.push(dec::LOCATION);
                    out.push(new_loc);
                    out.extend_from_slice(&inst[4..]);
                    loc_seen.insert(inst[1], true);
                    pc += wc;
                    continue;
                }
                dec::COMPONENT if wc >= 4 => {
                    comp_seen.insert(inst[1], true);
                    if new_comp != 0 {
                        out.push(inst[0]);
                        out.push(inst[1]);
                        out.push(dec::COMPONENT);
                        out.push(u32::from(new_comp));
                        out.extend_from_slice(&inst[4..]);
                    }
                    pc += wc;
                    continue;
                }
                dec::PER_PRIMITIVE_EXT => {
                    prim_seen.insert(inst[1], true);
                    if new_prim {
                        out.extend_from_slice(inst);
                    }
                    pc += wc;
                    continue;
                }
                _ => {}
            }
        }

        out.extend_from_slice(inst);
        pc += wc;
    }

    if !inserted_missing_decs {
        emit_missing_link_decs(&mut out, &patches, &loc_seen, &comp_seen, &prim_seen);
    }
    Ok(Some(out))
}

fn collect_replaced_ps_patches(
    vs_outputs: &[IoSemantic],
    ps_spv: &[u32],
    patches: &mut HashMap<u32, (u32, u8, bool)>,
    needs_mesh_ext: &mut bool,
) -> Result<(), ShaderError> {
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut input_vars: Vec<u32> = Vec::new();
    let mut locs: HashMap<u32, u32> = HashMap::new();
    let mut comps: HashMap<u32, u8> = HashMap::new();
    let mut prims: HashSet<u32> = HashSet::new();
    let mut builtins: HashSet<u32> = HashSet::new();

    let mut pc = 5usize;
    while pc < ps_spv.len() {
        let w = ps_spv[pc];
        let wc = (w >> 16) as usize;
        let opc = (w & 0xFFFF) as u16;
        if wc == 0 || pc + wc > ps_spv.len() {
            return Err(ShaderError::Malformed("truncated SPIR-V instruction"));
        }
        let inst = &ps_spv[pc..pc + wc];
        match opc {
            op::NAME if wc >= 3 => {
                names.insert(inst[1], decode_spv_str(&inst[2..]));
            }
            op::VARIABLE if wc >= 4 && inst[3] == storage::INPUT => {
                input_vars.push(inst[2]);
            }
            op::DECORATE if wc >= 3 => match inst[2] {
                dec::LOCATION if wc >= 4 => {
                    locs.insert(inst[1], inst[3]);
                }
                dec::COMPONENT if wc >= 4 => {
                    comps.insert(inst[1], inst[3] as u8);
                }
                dec::PER_PRIMITIVE_EXT => {
                    prims.insert(inst[1]);
                }
                dec::BUILTIN => {
                    builtins.insert(inst[1]);
                }
                _ => {}
            },
            _ => {}
        }
        pc += wc;
    }

    for var_id in input_vars {
        if builtins.contains(&var_id) {
            continue;
        }
        let Some(name) = names.get(&var_id) else {
            continue;
        };
        let Some((sem_name, sem_idx)) = parse_dxc_input_semantic(name) else {
            continue;
        };
        let Some(vs_out) = vs_outputs.iter().find(|o| {
            o.kind == 0 && o.index == sem_idx && o.name.eq_ignore_ascii_case(sem_name)
        }) else {
            continue;
        };
        let cur_loc = locs.get(&var_id).copied();
        let cur_comp = comps.get(&var_id).copied().unwrap_or(0);
        let cur_prim = prims.contains(&var_id);
        if cur_loc != Some(vs_out.location)
            || cur_comp != vs_out.component
            || cur_prim != vs_out.per_primitive
        {
            if vs_out.per_primitive && !cur_prim {
                *needs_mesh_ext = true;
            }
            patches.insert(
                var_id,
                (vs_out.location, vs_out.component, vs_out.per_primitive),
            );
        }
    }
    Ok(())
}

fn parse_dxc_input_semantic(name: &str) -> Option<(&str, u32)> {
    let rest = name.strip_prefix("in.var.")?;
    let split = rest.rfind(|c: char| !c.is_ascii_digit()).map_or(0, |i| i + 1);
    let (sem_name, idx_str) = rest.split_at(split);
    if sem_name.is_empty() {
        return None;
    }
    let sem_idx = if idx_str.is_empty() {
        0
    } else {
        idx_str.parse::<u32>().ok()?
    };
    Some((sem_name, sem_idx))
}

fn decode_spv_str(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn emit_missing_link_decs(
    out: &mut Vec<u32>,
    patches: &HashMap<u32, (u32, u8, bool)>,
    loc_seen: &HashMap<u32, bool>,
    comp_seen: &HashMap<u32, bool>,
    prim_seen: &HashMap<u32, bool>,
) {
    let mut keys: Vec<u32> = patches.keys().copied().collect();
    keys.sort_unstable();
    for var_id in keys {
        let (new_loc, new_comp, new_prim) = patches[&var_id];
        if !loc_seen.get(&var_id).copied().unwrap_or(false) {
            out.push((4u32 << 16) | u32::from(op::DECORATE));
            out.push(var_id);
            out.push(dec::LOCATION);
            out.push(new_loc);
        }
        if new_comp != 0 && !comp_seen.get(&var_id).copied().unwrap_or(false) {
            out.push((4u32 << 16) | u32::from(op::DECORATE));
            out.push(var_id);
            out.push(dec::COMPONENT);
            out.push(u32::from(new_comp));
        }
        if new_prim && !prim_seen.get(&var_id).copied().unwrap_or(false) {
            out.push((3u32 << 16) | u32::from(op::DECORATE));
            out.push(var_id);
            out.push(dec::PER_PRIMITIVE_EXT);
        }
    }
}

fn is_pre_global_opcode(opc: u16) -> bool {
    matches!(
        opc,
        op::CAPABILITY
            | op::EXTENSION
            | op::EXT_INST_IMPORT
            | op::MEMORY_MODEL
            | op::ENTRY_POINT
            | op::EXECUTION_MODE
            | op::STRING
            | op::SOURCE_EXTENSION
            | op::SOURCE
            | op::SOURCE_CONTINUED
            | op::NAME
            | op::MEMBER_NAME
            | op::DECORATE
            | op::MEMBER_DECORATE
            | op::DECORATION_GROUP
            | op::GROUP_DECORATE
            | op::GROUP_MEMBER_DECORATE
            | 330
            | 331
            | 332
            | 5632
            | 5633
    )
}

fn emit_demote_if(ctx: &mut LowerCtx<'_>, cond: SpvId) {
    ctx.b.require_cap(cap::DEMOTE_TO_HELPER_INVOCATION);
    let (then_blk, merge_blk) = ctx.begin_guarded(cond);
    ctx.b.emit(then_blk, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
    ctx.end_guarded(merge_blk);
}

fn sig_scalar_ty(comp: u8) -> ScalarTy {
    match comp {
        9 => ScalarTy::F32,
        4 => ScalarTy::I32,
        _ => ScalarTy::U32,
    }
}

fn sig_val_ty(b: &mut SpvBuilder, comp: u8, cols: u8) -> SpvId {
    let s = sig_scalar_ty(comp);
    if cols <= 1 {
        b.ty(TypeKey::Scalar(s))
    } else {
        b.ty_vec(s, cols.min(4))
    }
}

fn sig_semantic(e: &SigElement, location: u32, per_primitive: bool, var_id: SpvId) -> IoSemantic {
    IoSemantic {
        name: e.name.clone(),
        index: e.index,
        kind: e.kind,
        comp: e.comp,
        row: e.row.unwrap_or(0),
        col: e.col,
        cols: e.cols,
        location,
        component: e.col,
        per_primitive,
        var_id,
    }
}

fn decorate_ps_interp(b: &mut SpvBuilder, var: SpvId, mode: u8, comp: u8) {
    if comp != 9 {
        b.decorate(var, dec::FLAT, &[]);
        return;
    }
    match mode {
        1 => b.decorate(var, dec::FLAT, &[]),
        3 => b.decorate(var, dec::CENTROID, &[]),
        4 => b.decorate(var, dec::NO_PERSPECTIVE, &[]),
        5 => {
            b.decorate(var, dec::NO_PERSPECTIVE, &[]);
            b.decorate(var, dec::CENTROID, &[]);
        }
        6 => {
            b.require_cap(cap::SAMPLE_RATE_SHADING);
            b.decorate(var, dec::SAMPLE, &[]);
        }
        7 => {
            b.require_cap(cap::SAMPLE_RATE_SHADING);
            b.decorate(var, dec::NO_PERSPECTIVE, &[]);
            b.decorate(var, dec::SAMPLE, &[]);
        }
        _ => {}
    }
}

fn inferred_ps_interp(ctx: &LowerCtx<'_>, row: u8) -> Option<u8> {
    for (_, interp) in &ctx.io.interps {
        match *interp {
            Interp::Interpolated {
                attribute,
                barycentric,
                ..
            } if attribute.row == row => return interp_mode(barycentric),
            Interp::Vertex {
                attribute,
                vertex: 2,
            } if attribute.row == row => return Some(1),
            _ => {}
        }
    }
    None
}

fn early_depth(io: &StageIo, outputs: &[SigElement]) -> bool {
    const DEPTH_BEFORE_SHADER: u32 = 1 << 12;
    const EXPORTS: u32 = 0b111 | (1 << 8);
    let StageIo::Ps {
        db_shader_control, ..
    } = io
    else {
        return false;
    };
    db_shader_control & DEPTH_BEFORE_SHADER != 0
        && db_shader_control & EXPORTS == 0
        && !outputs
            .iter()
            .any(|o| matches!(o.kind, 14 | 17 | 18 | 19 | 20))
}

fn one_dimensional_cs(ctx: &LowerCtx<'_>) -> bool {
    const MOST: u32 = 20;
    let reads = |c| ctx.io.inputs.iter().any(|i| i.1 == Input::GroupId(c));
    let words = ctx
        .native
        .layout
        .iter()
        .map(|e| u32::from(e.user_data) + e.sgprs)
        .max()
        .unwrap_or(0);
    matches!(ctx.native.io, StageIo::Cs(_))
        && reads(0)
        && !reads(1)
        && !reads(2)
        && words <= MOST
        && !crate::spill::is_spilled(ctx.native)
}

fn ensure_flat_tid(ctx: &mut LowerCtx<'_>) -> SpvId {
    if let Some(id) = ctx.flat_tid {
        return id;
    }
    let u32_ty = ctx.b.ty_u32();
    let var = ctx.builtin_var(storage::INPUT, builtin::LOCAL_INVOCATION_INDEX, u32_ty);
    let val = ctx.b.emit_res(ctx.entry, op::LOAD, u32_ty, &[var]);
    ctx.flat_tid = Some(val);
    val
}

fn find_input(inputs: &[SigElement], row: u8, channel: u8) -> Option<(usize, u8)> {
    inputs.iter().enumerate().find_map(|(id, e)| {
        let r = e.row?;
        (r == u32::from(row) && channel >= e.col && channel < e.col + e.cols)
            .then(|| (id, channel - e.col))
    })
}

fn is_per_vertex(ctx: &LowerCtx<'_>, row: u8) -> bool {
    ctx.io.interps.iter().any(|(_, i)| match *i {
        Interp::Weighted { attribute } => attribute.row == row,
        Interp::Vertex { attribute, vertex } => {
            attribute.row == row && vertex != 2 && is_interpolated(ctx, row)
        }
        Interp::Interpolated { .. } => false,
    })
}

fn is_interpolated(ctx: &LowerCtx<'_>, row: u8) -> bool {
    ctx.io.interps.iter().any(|(_, i)| match *i {
        Interp::Interpolated { attribute, .. } | Interp::Weighted { attribute } => {
            attribute.row == row
        }
        Interp::Vertex { .. } => false,
    })
}

fn interp_mode(kind: Barycentric) -> Option<u8> {
    Some(match kind {
        Barycentric::PerspectiveCenter => 2,
        Barycentric::PerspectiveCentroid => 3,
        Barycentric::PerspectiveSample => 6,
        Barycentric::LinearCenter => 4,
        Barycentric::LinearCentroid => 5,
        Barycentric::LinearSample => 7,
        Barycentric::PerspectivePullModel => return None,
    })
}

fn load_barycentric_sval(
    ctx: &mut LowerCtx<'_>,
    block: super::types::BlockId,
    kind: Barycentric,
    index: u8,
) -> SVal {
    if index > 1 || kind == Barycentric::PerspectivePullModel {
        return SVal::Missing("pull-model barycentrics");
    }
    ctx.b.require_cap(cap::FRAGMENT_BARYCENTRIC_KHR);
    let (builtin_id, qual) = match kind {
        Barycentric::PerspectiveCenter => (builtin::BARY_COORD_KHR, 0u32),
        Barycentric::PerspectiveCentroid => (builtin::BARY_COORD_KHR, 1u32),
        Barycentric::PerspectiveSample => (builtin::BARY_COORD_KHR, 2u32),
        Barycentric::LinearCenter => (builtin::BARY_COORD_NO_PERSP_KHR, 0u32),
        Barycentric::LinearCentroid => (builtin::BARY_COORD_NO_PERSP_KHR, 1u32),
        Barycentric::LinearSample => (builtin::BARY_COORD_NO_PERSP_KHR, 2u32),
        Barycentric::PerspectivePullModel => return SVal::Missing("pull-model barycentrics"),
    };
    let v3 = ctx.b.ty_vec(ScalarTy::F32, 3);
    // SPIR-V forbids two variables with the same BuiltIn in one entry point.
    let key = (storage::INPUT, builtin_id);
    let var = if let Some(&v) = ctx.builtin_vars.get(&key) {
        v
    } else {
        let ptr_ty = ctx.b.ty_ptr(storage::INPUT, v3);
        let v = ctx.b.add_global_var(ptr_ty, storage::INPUT);
        ctx.b.decorate(v, dec::BUILTIN, &[builtin_id]);
        if qual == 1 {
            ctx.b.decorate(v, dec::CENTROID, &[]);
        } else if qual == 2 {
            ctx.b.require_cap(cap::SAMPLE_RATE_SHADING);
            ctx.b.decorate(v, dec::SAMPLE, &[]);
        }
        ctx.builtin_vars.insert(key, v);
        v
    };
    let f32_ty = ctx.b.ty_f32();
    let u32_ty = ctx.b.ty_u32();
    let bc = ctx.b.emit_res(block, op::LOAD, v3, &[var]);
    // Vulkan BaryCoordKHR is (1-i-j, i, j), so console i=0 -> .y (1) and j=1 -> .z (2).
    let comp = ctx.b.emit_res(
        block,
        op::COMPOSITE_EXTRACT,
        f32_ty,
        &[bc, u32::from(index + 1)],
    );
    let bits = ctx.b.emit_res(block, op::BITCAST, u32_ty, &[comp]);
    SVal::U32(bits)
}

fn load_input_channel_u32(
    ctx: &mut LowerCtx<'_>,
    block: super::types::BlockId,
    id: usize,
    col: u8,
) -> Result<SpvId, &'static str> {
    let &var = ctx
        .io_input_vars
        .get(&id)
        .ok_or("an undeclared input variable")?;
    let e = &ctx.inputs[id];
    let comp = e.comp;
    let cols = e.cols;
    let kind = e.kind;
    let u32_ty = ctx.b.ty_u32();
    if kind == 13 {
        let bool_ty = ctx.b.ty_bool();
        let ff = ctx.b.emit_res(block, op::LOAD, bool_ty, &[var]);
        let one = ctx.b.const_u32(1);
        let zero = ctx.b.const_u32(0);
        return Ok(ctx.b.emit_res(block, op::SELECT, u32_ty, &[ff, one, zero]));
    }
    if kind == 14 {
        let ptr_u32 = ctx.b.ty_ptr(storage::INPUT, u32_ty);
        let c0 = ctx.b.const_u32(0);
        let ptr = ctx.b.emit_res(block, op::ACCESS_CHAIN, ptr_u32, &[var, c0]);
        return Ok(ctx.b.emit_res(block, op::LOAD, u32_ty, &[ptr]));
    }
    let val_ty = sig_val_ty(&mut ctx.b, comp, cols);
    let scalar = sig_scalar_ty(comp);
    let scalar_ty = ctx.b.ty(TypeKey::Scalar(scalar));
    let loaded = ctx.b.emit_res(block, op::LOAD, val_ty, &[var]);
    let elem = if cols <= 1 {
        loaded
    } else {
        ctx.b.emit_res(
            block,
            op::COMPOSITE_EXTRACT,
            scalar_ty,
            &[loaded, u32::from(col)],
        )
    };
    Ok(if scalar == ScalarTy::U32 {
        elem
    } else {
        ctx.b.emit_res(block, op::BITCAST, u32_ty, &[elem])
    })
}

fn load_vertex_channel_f32(
    ctx: &mut LowerCtx<'_>,
    id: usize,
    col: u8,
    vertex: u32,
) -> Result<SpvId, &'static str> {
    let &var = ctx
        .io_input_vars
        .get(&id)
        .ok_or("an undeclared per-vertex input")?;
    let comp = ctx.inputs[id].comp;
    let cols = ctx.inputs[id].cols;
    let elem_ty = sig_val_ty(&mut ctx.b, comp, cols);
    let scalar = sig_scalar_ty(comp);
    let scalar_ty = ctx.b.ty(TypeKey::Scalar(scalar));
    let ptr_elem = ctx.b.ty_ptr(storage::INPUT, elem_ty);
    let vi = ctx.b.const_u32(vertex);
    let ptr = ctx
        .b
        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_elem, &[var, vi]);
    let loaded = ctx.b.emit_res(ctx.cur, op::LOAD, elem_ty, &[ptr]);
    let ch = if cols <= 1 {
        loaded
    } else {
        ctx.b.emit_res(
            ctx.cur,
            op::COMPOSITE_EXTRACT,
            scalar_ty,
            &[loaded, u32::from(col)],
        )
    };
    if scalar == ScalarTy::F32 {
        Ok(ch)
    } else {
        Ok(ctx.as_f32(ch))
    }
}

fn eval_channel_with_add(
    ctx: &mut LowerCtx<'_>,
    row: u8,
    ch: u8,
    eval: InterpEval,
    add: Option<SpvId>,
) -> Result<SpvId, &'static str> {
    let (id, col) = find_input(&ctx.inputs, row, ch).ok_or("an input the signature lacks")?;
    let f32_ty = ctx.b.ty_f32();
    let val_f32 = match eval {
        InterpEval::Mode(_) => {
            if is_per_vertex(ctx, row) {
                load_vertex_channel_f32(ctx, id, col, 0)?
            } else {
                let bits = load_input_channel_u32(ctx, ctx.cur, id, col)?;
                ctx.as_f32(bits)
            }
        }
        InterpEval::Weights { p0, i, j } => {
            let v0 = load_vertex_channel_f32(ctx, id, col, 0)?;
            let mut acc = p0.then_some(v0);
            for (k, w) in [(1u32, i), (2u32, j)] {
                let Some(w) = w else {
                    continue;
                };
                let vk = load_vertex_channel_f32(ctx, id, col, k)?;
                let d = ctx.b.emit_res(ctx.cur, op::F_SUB, f32_ty, &[vk, v0]);
                acc = Some(match acc {
                    Some(a) => ctx.b.emit_glsl(ctx.cur, glsl_op::FMA, f32_ty, &[w, d, a]),
                    None => ctx.b.emit_res(ctx.cur, op::F_MUL, f32_ty, &[w, d]),
                });
            }
            acc.ok_or("an interpolation")?
        }
    };
    Ok(match add {
        Some(a) => ctx.b.emit_res(ctx.cur, op::F_ADD, f32_ty, &[a, val_f32]),
        None => val_f32,
    })
}

fn eval_float_operand(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    opnd: Option<Operand>,
) -> Result<SpvId, &'static str> {
    let opnd = opnd.ok_or("an interpolation operand")?;
    let bits = match opnd {
        Operand::Vector { reg, .. } => {
            let v = inst
                .read(Reg::V(reg))
                .ok_or("missing interpolation operand")?;
            ctx.u32_of(v)?
        }
        Operand::Scalar { code, .. } => {
            let v = inst
                .read(Reg::S(code))
                .ok_or("missing interpolation operand")?;
            ctx.u32_of(v)?
        }
        Operand::Const(c) => ctx
            .inline_const(c)
            .ok_or("unsupported inline constant in interpolation")?,
        Operand::Literal(lit) => ctx.b.const_u32(lit),
        _ => return Err("unsupported interpolation operand"),
    };
    Ok(ctx.as_f32(bits))
}

fn f16_half_to_f32(ctx: &mut LowerCtx<'_>, bits: SpvId, high: bool) -> SpvId {
    let v2 = ctx.b.ty_vec(ScalarTy::F32, 2);
    let f32_ty = ctx.b.ty_f32();
    let unpacked = ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::UNPACK_HALF2X16, v2, &[bits]);
    let comp = u32::from(high);
    ctx.b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[unpacked, comp])
}

fn merge_low_half(ctx: &mut LowerCtx<'_>, inst: &Inst, reg: u8, lo: SpvId) -> SpvId {
    let u32_ty = ctx.b.ty_u32();
    let old = inst
        .read(Reg::V(reg))
        .and_then(|o| ctx.u32_of(o).ok())
        .unwrap_or_else(|| ctx.b.const_u32(0));
    let hi_mask = ctx.b.const_u32(0xFFFF_0000);
    let lo_mask = ctx.b.const_u32(0xFFFF);
    let old_hi = ctx
        .b
        .emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[old, hi_mask]);
    let lo_clamped = ctx
        .b
        .emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[lo, lo_mask]);
    ctx.b
        .emit_res(ctx.cur, op::BITWISE_OR, u32_ty, &[old_hi, lo_clamped])
}

fn store_output_vector(
    ctx: &mut LowerCtx<'_>,
    id: usize,
    bits: &[SpvId],
) -> Result<(), &'static str> {
    let &var = ctx
        .io_output_vars
        .get(&id)
        .ok_or("an undeclared output variable")?;
    let e = &ctx.outputs[id];
    let scalar = if e.kind == 3 {
        ScalarTy::F32
    } else {
        sig_scalar_ty(e.comp)
    };
    let typed: Vec<SpvId> = bits
        .iter()
        .map(|&b| match scalar {
            ScalarTy::F32 => ctx.as_f32(b),
            ScalarTy::I32 => ctx.as_i32(b),
            _ => b,
        })
        .collect();
    let vec_ty = ctx.b.ty_vec(scalar, bits.len() as u8);
    let vec_val = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec_ty, &typed);
    ctx.b.emit(ctx.cur, op::STORE, &[var, vec_val]);
    Ok(())
}

fn store_output_channel(
    ctx: &mut LowerCtx<'_>,
    id: usize,
    col: u8,
    bits: SpvId,
) -> Result<(), &'static str> {
    let &var = ctx
        .io_output_vars
        .get(&id)
        .ok_or("an undeclared output variable")?;
    let e = &ctx.outputs[id];
    let kind = e.kind;
    let comp = e.comp;
    let cols = e.cols;

    if kind == 14 {
        let u32_ty = ctx.b.ty_u32();
        let ptr_u32 = ctx.b.ty_ptr(storage::OUTPUT, u32_ty);
        let c0 = ctx.b.const_u32(0);
        let ptr = ctx
            .b
            .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_u32, &[var, c0]);
        ctx.b.emit(ctx.cur, op::STORE, &[ptr, bits]);
        return Ok(());
    }
    if matches!(kind, 17 | 18 | 19) {
        let f = ctx.as_f32(bits);
        ctx.b.emit(ctx.cur, op::STORE, &[var, f]);
        return Ok(());
    }
    if kind == 20 {
        ctx.b.emit(ctx.cur, op::STORE, &[var, bits]);
        return Ok(());
    }
    if matches!(kind, 4 | 5) {
        let iv = ctx.as_i32(bits);
        ctx.b.emit(ctx.cur, op::STORE, &[var, iv]);
        return Ok(());
    }
    if matches!(kind, 6 | 7) {
        return store_clip_cull_channel(ctx, id, col, bits);
    }

    let scalar = if kind == 3 {
        ScalarTy::F32
    } else {
        sig_scalar_ty(comp)
    };
    let typed = match scalar {
        ScalarTy::F32 => ctx.as_f32(bits),
        ScalarTy::I32 => ctx.as_i32(bits),
        _ => bits,
    };
    if cols <= 1 && kind != 3 {
        ctx.b.emit(ctx.cur, op::STORE, &[var, typed]);
    } else {
        let scalar_ty = ctx.b.ty(TypeKey::Scalar(scalar));
        let ptr_scalar = ctx.b.ty_ptr(storage::OUTPUT, scalar_ty);
        let ci = ctx.b.const_u32(u32::from(col));
        let ptr = ctx
            .b
            .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_scalar, &[var, ci]);
        ctx.b.emit(ctx.cur, op::STORE, &[ptr, typed]);
    }
    Ok(())
}

fn store_clip_cull_channel(
    ctx: &mut LowerCtx<'_>,
    id: usize,
    col: u8,
    bits: SpvId,
) -> Result<(), &'static str> {
    let kind = ctx.outputs[id].kind;
    let target_index = ctx.outputs[id].index;
    let builtin_id = if kind == 6 {
        builtin::CLIP_DISTANCE
    } else {
        builtin::CULL_DISTANCE
    };
    let &var = ctx
        .builtin_vars
        .get(&(storage::OUTPUT, builtin_id))
        .ok_or("undeclared clip/cull distance builtin")?;
    let base: u32 = ctx
        .outputs
        .iter()
        .filter(|o| o.kind == kind && o.index < target_index)
        .map(|o| u32::from(o.cols))
        .sum();
    let f32_ty = ctx.b.ty_f32();
    let ptr_f32 = ctx.b.ty_ptr(storage::OUTPUT, f32_ty);
    let idx = ctx.b.const_u32(base + u32::from(col));
    let ptr = ctx
        .b
        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_f32, &[var, idx]);
    let f = ctx.as_f32(bits);
    ctx.b.emit(ctx.cur, op::STORE, &[ptr, f]);
    Ok(())
}

fn resolve_packed_input(
    elements: &[SigElement],
    packs: &[(u8, Option<u8>)],
    pack2: bool,
    row: u8,
    h: u8,
) -> Option<(u8, u8)> {
    if pack2 {
        packed_half(elements, packs, row, h)
    } else {
        h.is_multiple_of(2).then_some((row, h / 2))
    }
}

type PackedLayout = Vec<(u8, Vec<(u8, u8, u8, u8)>)>;

fn packed_layout(elements: &[SigElement], packs: &[(u8, Option<u8>)]) -> PackedLayout {
    let of_row = |r: u8| {
        let mut of: Vec<&SigElement> = elements
            .iter()
            .filter(|e| e.row == Some(u32::from(r)))
            .collect();
        of.sort_by_key(|e| e.col);
        of
    };
    let mut packs = packs.to_vec();
    packs.sort_unstable();
    packs.dedup_by_key(|p| p.0);
    let mut layout: Vec<(u8, u8, Vec<(u8, u8, u8, u8)>)> = Vec::new();
    let mut behind = Vec::new();
    for &(a, b) in &packs {
        let mut placed = Vec::new();
        let mut at = 0u8;
        if !of_row(a).is_empty() {
            for r in [Some(a), b].into_iter().flatten() {
                let of = of_row(r);
                let Some((lead, more)) = of.split_first() else {
                    continue;
                };
                placed.push((at, r, lead.col, lead.cols));
                at += lead.cols.div_ceil(2);
                behind.extend(more.iter().map(|e| (r, e.col, e.cols)));
            }
        }
        layout.push((a, at, placed));
    }
    behind.sort_unstable();
    for (r, col, cols) in behind {
        let need = cols.div_ceil(2);
        if let Some(p) = layout.iter_mut().find(|p| p.1 + need <= 4) {
            p.2.push((p.1, r, col, cols));
            p.1 += need;
        }
    }
    layout.into_iter().map(|(a, _, of)| (a, of)).collect()
}

pub(super) fn packed_half(
    elements: &[SigElement],
    packs: &[(u8, Option<u8>)],
    a: u8,
    h: u8,
) -> Option<(u8, u8)> {
    let layout = packed_layout(elements, packs);
    let (_, of) = layout.iter().find(|p| p.0 == a)?;
    of.iter().find_map(|&(dword, row, col, cols)| {
        let k = h.checked_sub(2 * dword)?;
        (k < cols).then_some((row, col + k))
    })
}

fn input_packs(io: &StageIo, inputs: &[SigElement]) -> Vec<(u8, Option<u8>)> {
    let StageIo::Ps {
        inputs: entries, ..
    } = io
    else {
        return Vec::new();
    };
    let partners = half_input_partners(io, inputs);
    entries
        .iter()
        .filter(|i| i.fp16 && i.pack2)
        .map(|i| {
            let b = if i.row2 != i.row {
                Some(i.row2)
            } else {
                partners.get(&i.row).copied()
            };
            (i.row, b)
        })
        .collect()
}

fn half_input_partners(io: &StageIo, inputs: &[SigElement]) -> HashMap<u8, u8> {
    let StageIo::Ps {
        inputs: entries, ..
    } = io
    else {
        return HashMap::new();
    };
    let packed = || entries.iter().filter(|i| i.fp16 && i.pack2);
    let mut free: Vec<u8> = inputs
        .iter()
        .filter(|e| e.half && e.kind == 0)
        .filter_map(|e| u8::try_from(e.row?).ok())
        .filter(|&r| !entries.iter().any(|i| i.row == r))
        .filter(|&r| !packed().any(|i| i.row2 != i.row && i.row2 == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut missing: Vec<_> = packed().filter(|i| i.row2 == i.row).collect();
    missing.sort_by_key(|i| i.row);
    let mut partners = HashMap::new();
    for i in missing {
        if let Some(k) = free.iter().position(|&r| r > i.row) {
            partners.insert(i.row, free.remove(k));
        }
    }
    partners
}

pub(super) fn half_outputs(io: &StageIo, outputs: &[SigElement]) -> HashMap<u8, (bool, Option<u8>)> {
    let entries = match io {
        StageIo::Vs { outputs, .. } => outputs,
        StageIo::Ms(ms) => &ms.outputs,
        _ => return HashMap::new(),
    };
    let per_vertex = || entries.iter().filter(|o| o.param & 0x80 == 0);
    let mut free: Vec<u8> = outputs
        .iter()
        .filter(|e| e.half && e.kind == 0)
        .filter_map(|e| u8::try_from(e.row?).ok())
        .filter(|&r| !per_vertex().any(|o| o.row == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut halves: Vec<_> = per_vertex().filter(|o| o.fp16).collect();
    halves.sort_by_key(|o| o.row);
    halves
        .into_iter()
        .map(|o| {
            let b = o
                .pack2
                .then(|| free.iter().position(|&r| r > o.row))
                .flatten();
            (o.row, (o.pack2, b.map(|i| free.remove(i))))
        })
        .collect()
}

use std::collections::{BTreeSet, HashMap};

use crate::emit::container::{MESH_OUTPUT_LIMIT, SigElement, mesh_output_bytes};
use crate::io::{Export, Target};
use crate::ir::Inst;
use crate::native::{StageIo, Usage};

use super::types::{ScalarTy, SpvId, TypeKey, builtin, cap, dec, exec_mode, glsl_op, op, storage};
use super::{IoSemantic, LowerCtx, SpirvMeshInfo};

const MAX_MESH_THREADS: u32 = 128;
const MAX_MESH_VERTICES: u32 = 256;
const MAX_MESH_PRIMITIVES: u32 = 256;

fn sig_scalar_ty(comp: u8) -> ScalarTy {
    match comp {
        4 => ScalarTy::I32,
        1 | 5 => ScalarTy::U32,
        _ => ScalarTy::F32,
    }
}

fn mesh_thread(ctx: &mut LowerCtx<'_>) -> SpvId {
    if let Some(id) = ctx.flat_tid {
        return id;
    }
    let u32_ty = ctx.b.ty_u32();
    let var = ctx.builtin_var(storage::INPUT, builtin::LOCAL_INVOCATION_INDEX, u32_ty);
    let id = ctx.b.emit_res(ctx.entry, op::LOAD, u32_ty, &[var]);
    ctx.flat_tid = Some(id);
    id
}

fn prim_indices_builtin(topology: u8) -> (u32, u8) {
    if topology == 1 {
        (builtin::PRIMITIVE_LINE_INDICES_EXT, 2)
    } else {
        (builtin::PRIMITIVE_TRIANGLE_INDICES_EXT, 3)
    }
}

fn ensure_position_var(ctx: &mut LowerCtx<'_>, max_v: u32) -> SpvId {
    if let Some(&id) = ctx.builtin_vars.get(&(storage::OUTPUT, builtin::POSITION)) {
        return id;
    }
    let vec4_ty = ctx.b.ty_vec(ScalarTy::F32, 4);
    let arr_ty = ctx.b.ty(TypeKey::Array(vec4_ty, max_v));
    let var = ctx.builtin_var(storage::OUTPUT, builtin::POSITION, arr_ty);
    ctx.b.decorate(var, dec::INVARIANT, &[]);
    var
}

fn ensure_cull_prim_var(ctx: &mut LowerCtx<'_>, max_p: u32) -> SpvId {
    if let Some(&id) = ctx
        .builtin_vars
        .get(&(storage::OUTPUT, builtin::CULL_PRIMITIVE_EXT))
    {
        return id;
    }
    let bool_ty = ctx.b.ty_bool();
    let arr_ty = ctx.b.ty(TypeKey::Array(bool_ty, max_p));
    let var = ctx.builtin_var(storage::OUTPUT, builtin::CULL_PRIMITIVE_EXT, arr_ty);
    ctx.b.decorate(var, dec::PER_PRIMITIVE_EXT, &[]);
    var
}

fn ensure_prim_indices_var(ctx: &mut LowerCtx<'_>, max_p: u32, topology: u8) -> SpvId {
    let (bi, corners) = prim_indices_builtin(topology);
    let vec_ty = ctx.b.ty_vec(ScalarTy::U32, corners);
    let arr_ty = ctx.b.ty(TypeKey::Array(vec_ty, max_p));
    ctx.builtin_var(storage::OUTPUT, bi, arr_ty)
}

fn ensure_dist_var(ctx: &mut LowerCtx<'_>, kind: u8, max_v: u32, count: u32) -> SpvId {
    let (bi, req_cap) = if kind == 6 {
        (builtin::CLIP_DISTANCE, cap::CLIP_DISTANCE)
    } else {
        (builtin::CULL_DISTANCE, cap::CULL_DISTANCE)
    };
    ctx.b.require_cap(req_cap);
    let f32_ty = ctx.b.ty_f32();
    let inner = ctx.b.ty(TypeKey::Array(f32_ty, count));
    let outer = ctx.b.ty(TypeKey::Array(inner, max_v));
    ctx.builtin_var(storage::OUTPUT, bi, outer)
}

fn push_semantic(
    out: &mut Vec<IoSemantic>,
    el: &SigElement,
    location: u32,
    per_primitive: bool,
    var_id: SpvId,
) {
    out.push(IoSemantic {
        name: el.name.clone(),
        index: el.index,
        kind: el.kind,
        comp: el.comp,
        row: el.row.unwrap_or(0),
        col: el.col,
        cols: el.cols,
        location,
        component: el.col,
        per_primitive,
        var_id,
    });
}

pub(super) fn declare_mesh_outputs(ctx: &mut LowerCtx<'_>) -> Result<(), &'static str> {
    let StageIo::Ms(ms) = &ctx.native.io else {
        return Err("declare_mesh_outputs called on non-mesh stage");
    };
    let threads = ms.threads;
    let topology = ms.topology;
    if topology != 1 && topology != 2 {
        return Err("unsupported mesh topology");
    }
    let mut max_v = ms.max_vertices;
    let mut max_p = ms.max_primitives;
    if threads > MAX_MESH_THREADS || max_v > MAX_MESH_VERTICES || max_p > MAX_MESH_PRIMITIVES {
        return Err("a mesh shader beyond the host's limits");
    }
    if mesh_output_bytes(&ctx.outputs, &ctx.prims, max_v, max_p) > MESH_OUTPUT_LIMIT {
        // Lane n writes only vertex n and primitive n, so maxima past threads are unreachable.
        max_v = max_v.min(threads);
        max_p = max_p.min(threads);
    }
    let max_v = max_v.max(1);
    let max_p = max_p.max(1);
    ctx.mesh_info = Some(SpirvMeshInfo {
        max_vertices: max_v,
        max_primitives: max_p,
        topology,
    });

    ctx.b.require_cap(cap::MESH_SHADING_EXT);
    ctx.b
        .add_exec_mode(exec_mode::LOCAL_SIZE, &[threads.max(1), 1, 1]);
    ctx.b.add_exec_mode(exec_mode::OUTPUT_VERTICES, &[max_v]);
    ctx.b
        .add_exec_mode(exec_mode::OUTPUT_PRIMITIVES_EXT, &[max_p]);
    if topology == 1 {
        ctx.b.add_exec_mode(exec_mode::OUTPUT_LINES_EXT, &[]);
    } else {
        ctx.b.add_exec_mode(exec_mode::OUTPUT_TRIANGLES_EXT, &[]);
    }

    let _ = ensure_prim_indices_var(ctx, max_p, topology);
    let _ = ensure_cull_prim_var(ctx, max_p);

    let clip_count: u32 = ctx
        .outputs
        .iter()
        .filter(|o| o.kind == 6)
        .map(|o| u32::from(o.cols))
        .sum();
    let cull_count: u32 = ctx
        .outputs
        .iter()
        .filter(|o| o.kind == 7)
        .map(|o| u32::from(o.cols))
        .sum();
    let clip_var = (clip_count > 0).then(|| ensure_dist_var(ctx, 6, max_v, clip_count));
    let cull_var = (cull_count > 0).then(|| ensure_dist_var(ctx, 7, max_v, cull_count));

    let outputs = ctx.outputs.clone();
    let mut max_osg_row = 0u32;
    for (idx, el) in outputs.iter().enumerate() {
        match el.kind {
            3 => {
                let var = ensure_position_var(ctx, max_v);
                ctx.io_output_vars.insert(idx, var);
                push_semantic(&mut ctx.output_semantics, el, 0, false, var);
            }
            6 => {
                if let Some(var) = clip_var {
                    ctx.io_output_vars.insert(idx, var);
                    push_semantic(&mut ctx.output_semantics, el, 0, false, var);
                }
            }
            7 => {
                if let Some(var) = cull_var {
                    ctx.io_output_vars.insert(idx, var);
                    push_semantic(&mut ctx.output_semantics, el, 0, false, var);
                }
            }
            0 => {
                let row = el.row.unwrap_or(0);
                max_osg_row = max_osg_row.max(row + 1);
                let s_ty = sig_scalar_ty(el.comp);
                let elem_ty = if el.cols <= 1 {
                    ctx.b.ty(TypeKey::Scalar(s_ty))
                } else {
                    ctx.b.ty_vec(s_ty, el.cols)
                };
                let arr_ty = ctx.b.ty(TypeKey::Array(elem_ty, max_v));
                let ptr_ty = ctx.b.ty_ptr(storage::OUTPUT, arr_ty);
                let var = ctx.b.add_global_var(ptr_ty, storage::OUTPUT);
                ctx.b.decorate(var, dec::LOCATION, &[row]);
                if el.col != 0 {
                    ctx.b.decorate(var, dec::COMPONENT, &[u32::from(el.col)]);
                }
                ctx.io_output_vars.insert(idx, var);
                push_semantic(&mut ctx.output_semantics, el, row, false, var);
            }
            _ => {}
        }
    }

    let prims = ctx.prims.clone();
    for (idx, el) in prims.iter().enumerate() {
        match el.kind {
            4 => {
                ctx.b.require_cap(cap::SHADER_LAYER);
                let i32_ty = ctx.b.ty_i32();
                let arr_ty = ctx.b.ty(TypeKey::Array(i32_ty, max_p));
                let var = ctx.builtin_var(storage::OUTPUT, builtin::LAYER, arr_ty);
                ctx.b.decorate(var, dec::PER_PRIMITIVE_EXT, &[]);
                ctx.io_prim_vars.insert(idx, var);
                push_semantic(&mut ctx.prim_output_semantics, el, 0, true, var);
            }
            5 => {
                ctx.b.require_cap(cap::SHADER_VIEWPORT_INDEX);
                let i32_ty = ctx.b.ty_i32();
                let arr_ty = ctx.b.ty(TypeKey::Array(i32_ty, max_p));
                let var = ctx.builtin_var(storage::OUTPUT, builtin::VIEWPORT_INDEX, arr_ty);
                ctx.b.decorate(var, dec::PER_PRIMITIVE_EXT, &[]);
                ctx.io_prim_vars.insert(idx, var);
                push_semantic(&mut ctx.prim_output_semantics, el, 0, true, var);
            }
            10 => {
                let u32_ty = ctx.b.ty_u32();
                let arr_ty = ctx.b.ty(TypeKey::Array(u32_ty, max_p));
                let var = ctx.builtin_var(storage::OUTPUT, builtin::PRIMITIVE_ID, arr_ty);
                ctx.b.decorate(var, dec::PER_PRIMITIVE_EXT, &[]);
                ctx.io_prim_vars.insert(idx, var);
                push_semantic(&mut ctx.prim_output_semantics, el, 0, true, var);
            }
            30 => {
                let var = ensure_cull_prim_var(ctx, max_p);
                ctx.io_prim_vars.insert(idx, var);
                push_semantic(&mut ctx.prim_output_semantics, el, 0, true, var);
            }
            0 => {
                let row = el.row.unwrap_or(0);
                let loc = max_osg_row + row;
                let s_ty = sig_scalar_ty(el.comp);
                let elem_ty = if el.cols <= 1 {
                    ctx.b.ty(TypeKey::Scalar(s_ty))
                } else {
                    ctx.b.ty_vec(s_ty, el.cols)
                };
                let arr_ty = ctx.b.ty(TypeKey::Array(elem_ty, max_p));
                let ptr_ty = ctx.b.ty_ptr(storage::OUTPUT, arr_ty);
                let var = ctx.b.add_global_var(ptr_ty, storage::OUTPUT);
                ctx.b.decorate(var, dec::LOCATION, &[loc]);
                if el.col != 0 {
                    ctx.b.decorate(var, dec::COMPONENT, &[u32::from(el.col)]);
                }
                ctx.b.decorate(var, dec::PER_PRIMITIVE_EXT, &[]);
                ctx.io_prim_vars.insert(idx, var);
                push_semantic(&mut ctx.prim_output_semantics, el, loc, true, var);
            }
            _ => {}
        }
    }

    Ok(())
}

pub(super) fn emit_mesh_entry_alloc(ctx: &mut LowerCtx<'_>) -> Result<(), &'static str> {
    let info = ctx.mesh_info.ok_or("mesh entry alloc outside mesh shader")?;
    let u32_ty = ctx.b.ty_u32();
    let max_v = ctx.b.const_u32(info.max_vertices);
    let max_p = ctx.b.const_u32(info.max_primitives);

    ctx.b.require_cap(cap::MESH_SHADING_EXT);
    ctx.b
        .emit(ctx.cur, op::SET_MESH_OUTPUTS_EXT, &[max_v, max_p]);

    // Default every allocated primitive to culled so unwritten lanes never emit stray geometry.
    let threads = ctx.threads.map_or(1, |t| t[0].max(1));
    let flat = mesh_thread(ctx);
    let bool_ty = ctx.b.ty_bool();
    let tr = ctx.b.const_bool(true);
    let zero = ctx.b.const_u32(0);
    let (_, corners) = prim_indices_builtin(info.topology);
    let idx_vec_ty = ctx.b.ty_vec(ScalarTy::U32, corners);
    let zero_idx = if corners == 2 {
        ctx.b.const_composite(idx_vec_ty, &[zero, zero])
    } else {
        ctx.b.const_composite(idx_vec_ty, &[zero, zero, zero])
    };
    let idx_var = ensure_prim_indices_var(ctx, info.max_primitives, info.topology);
    let cull_var = ensure_cull_prim_var(ctx, info.max_primitives);
    let ptr_idx_ty = ctx.b.ty_ptr(storage::OUTPUT, idx_vec_ty);
    let ptr_bool_ty = ctx.b.ty_ptr(storage::OUTPUT, bool_ty);

    let passes = info.max_primitives.div_ceil(threads);
    for pass in 0..passes {
        let p_idx = if pass == 0 {
            flat
        } else {
            let off = ctx.b.const_u32(pass * threads);
            ctx.b.emit_res(ctx.cur, op::I_ADD, u32_ty, &[flat, off])
        };
        let guard = ((pass + 1) * threads > info.max_primitives).then(|| {
            ctx.b
                .emit_res(ctx.cur, op::U_LESS_THAN, bool_ty, &[p_idx, max_p])
        });
        let merge = guard.map(|g| ctx.begin_guarded(g).1);
        let p_ptr = ctx
            .b
            .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_idx_ty, &[idx_var, p_idx]);
        ctx.b.emit(ctx.cur, op::STORE, &[p_ptr, zero_idx]);
        let c_ptr = ctx
            .b
            .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_bool_ty, &[cull_var, p_idx]);
        ctx.b.emit(ctx.cur, op::STORE, &[c_ptr, tr]);
        if let Some(m) = merge {
            ctx.end_guarded(m);
        }
    }

    Ok(())
}

pub(super) fn lower_gs_alloc_req(ctx: &mut LowerCtx<'_>, _inst: &Inst) -> Result<(), &'static str> {
    let _ = ctx.mesh_info.ok_or("GS_ALLOC_REQ outside mesh shader")?;
    Ok(())
}

fn unnamed_row(ctx: &LowerCtx<'_>) -> Option<u8> {
    let StageIo::Ms(ms) = &ctx.native.io else {
        return None;
    };
    let named = |r: u32| {
        ms.outputs
            .iter()
            .any(|o| o.param & 0x80 == 0 && o.usage != Usage::Other(0) && u32::from(o.row) == r)
    };
    let free: BTreeSet<u32> = ctx
        .outputs
        .iter()
        .filter(|o| o.kind == 0)
        .filter_map(|o| o.row)
        .filter(|&r| !named(r))
        .collect();
    let mut it = free.into_iter();
    match (it.next(), it.next()) {
        (Some(r), None) => u8::try_from(r).ok(),
        _ => None,
    }
}

fn combine_bounds_guard(
    ctx: &mut LowerCtx<'_>,
    guard: Option<SpvId>,
    flat: SpvId,
    limit: u32,
) -> Option<SpvId> {
    let threads = ctx.threads.map_or(u32::MAX, |t| t[0]);
    if limit == 0 || threads <= limit {
        return guard;
    }
    let bool_ty = ctx.b.ty_bool();
    let lim = ctx.b.const_u32(limit);
    let in_bounds = ctx
        .b
        .emit_res(ctx.cur, op::U_LESS_THAN, bool_ty, &[flat, lim]);
    Some(match guard {
        Some(g) => ctx
            .b
            .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[g, in_bounds]),
        None => in_bounds,
    })
}

fn store_mesh_dist_channel(
    ctx: &mut LowerCtx<'_>,
    id: usize,
    flat: SpvId,
    col: u8,
    val_u32: SpvId,
) -> Result<(), &'static str> {
    let kind = ctx.outputs[id].kind;
    let target_index = ctx.outputs[id].index;
    let &var = ctx
        .io_output_vars
        .get(&id)
        .ok_or("undeclared clip/cull distance variable")?;
    let base: u32 = ctx
        .outputs
        .iter()
        .filter(|o| o.kind == kind && o.index < target_index)
        .map(|o| u32::from(o.cols))
        .sum();
    let f32_ty = ctx.b.ty_f32();
    let ptr_f32 = ctx.b.ty_ptr(storage::OUTPUT, f32_ty);
    let c_idx = ctx.b.const_u32(base + u32::from(col));
    let ptr = ctx
        .b
        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_f32, &[var, flat, c_idx]);
    let val_f32 = ctx.as_f32(val_u32);
    ctx.b.emit(ctx.cur, op::STORE, &[ptr, val_f32]);
    Ok(())
}

fn store_mesh_vector(
    ctx: &mut LowerCtx<'_>,
    var: SpvId,
    flat: SpvId,
    comp: u8,
    vals_u32: &[SpvId],
) {
    let s_ty = sig_scalar_ty(comp);
    let vec_ty = ctx.b.ty_vec(s_ty, vals_u32.len() as u8);
    let ptr_ty = ctx.b.ty_ptr(storage::OUTPUT, vec_ty);
    let ptr = ctx
        .b
        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_ty, &[var, flat]);
    let typed: Vec<SpvId> = vals_u32
        .iter()
        .map(|&v| match s_ty {
            ScalarTy::F32 => ctx.as_f32(v),
            ScalarTy::I32 => ctx.as_i32(v),
            _ => v,
        })
        .collect();
    let vec_val = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec_ty, &typed);
    ctx.b.emit(ctx.cur, op::STORE, &[ptr, vec_val]);
}

fn store_mesh_channel(
    ctx: &mut LowerCtx<'_>,
    var: SpvId,
    flat: SpvId,
    comp: u8,
    cols: u8,
    col: u8,
    val_u32: SpvId,
) {
    let s_ty = sig_scalar_ty(comp);
    let scalar_ty = ctx.b.ty(TypeKey::Scalar(s_ty));
    let ptr_ty = ctx.b.ty_ptr(storage::OUTPUT, scalar_ty);
    let ptr = if cols <= 1 {
        ctx.b
            .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_ty, &[var, flat])
    } else {
        let c_col = ctx.b.const_u32(u32::from(col));
        ctx.b
            .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_ty, &[var, flat, c_col])
    };
    let typed = match s_ty {
        ScalarTy::F32 => ctx.as_f32(val_u32),
        ScalarTy::I32 => ctx.as_i32(val_u32),
        _ => val_u32,
    };
    ctx.b.emit(ctx.cur, op::STORE, &[ptr, typed]);
}

pub(super) fn lower_mesh_export(
    ctx: &mut LowerCtx<'_>,
    _inst: &Inst,
    exp: &Export,
    guard: Option<SpvId>,
) -> Result<(), &'static str> {
    if exp.compressed {
        return Err("a compressed export");
    }
    let info = ctx.mesh_info.ok_or("mesh export outside mesh shader")?;
    let flat = mesh_thread(ctx);

    if exp.target == Target::Primitive {
        let v = exp.values[0].ok_or("a primitive export without its indices")?;
        let x = ctx.u32_of(v)?;
        let eff_guard = combine_bounds_guard(ctx, guard, flat, info.max_primitives);
        let merge = eff_guard.map(|g| ctx.begin_guarded(g).1);
        let c = ctx.cur;
        let u32_ty = ctx.b.ty_u32();
        let bool_ty = ctx.b.ty_bool();
        let zero = ctx.b.const_u32(0);
        let sign_bit = ctx.b.const_u32(0x8000_0000);
        let mut culled = ctx
            .b
            .emit_res(c, op::U_GREATER_THAN_EQUAL, bool_ty, &[x, sign_bit]);

        let threads = ctx.threads.map_or(u32::MAX, |t| t[0]);
        let written = info.max_vertices.min(threads);
        let written_c = ctx.b.const_u32(written);
        let mask_c = ctx.b.const_u32(crate::emit::corner_index_mask());
        let (_, corners) = prim_indices_builtin(info.topology);

        let mut raw_idx = [zero; 3];
        for (k, slot) in raw_idx.iter_mut().enumerate().take(usize::from(corners)) {
            let shifted = if k == 0 {
                x
            } else {
                let sh = ctx.b.const_u32(10 * k as u32);
                ctx.b.emit_res(c, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[x, sh])
            };
            let idx = ctx
                .b
                .emit_res(c, op::BITWISE_AND, u32_ty, &[shifted, mask_c]);
            let past = ctx
                .b
                .emit_res(c, op::U_GREATER_THAN_EQUAL, bool_ty, &[idx, written_c]);
            culled = ctx.b.emit_res(c, op::LOGICAL_OR, bool_ty, &[culled, past]);
            *slot = idx;
        }

        let mut final_idx = [zero; 3];
        for k in 0..usize::from(corners) {
            final_idx[k] = ctx
                .b
                .emit_res(c, op::SELECT, u32_ty, &[culled, zero, raw_idx[k]]);
        }
        let vec_ty = ctx.b.ty_vec(ScalarTy::U32, corners);
        let vec_val = ctx.b.emit_res(
            c,
            op::COMPOSITE_CONSTRUCT,
            vec_ty,
            &final_idx[..usize::from(corners)],
        );
        let idx_var = ensure_prim_indices_var(ctx, info.max_primitives, info.topology);
        let ptr_vec = ctx.b.ty_ptr(storage::OUTPUT, vec_ty);
        let p_ptr = ctx
            .b
            .emit_res(c, op::ACCESS_CHAIN, ptr_vec, &[idx_var, flat]);
        ctx.b.emit(c, op::STORE, &[p_ptr, vec_val]);

        let cull_var = ensure_cull_prim_var(ctx, info.max_primitives);
        let ptr_bool = ctx.b.ty_ptr(storage::OUTPUT, bool_ty);
        let c_ptr = ctx
            .b
            .emit_res(c, op::ACCESS_CHAIN, ptr_bool, &[cull_var, flat]);
        ctx.b.emit(c, op::STORE, &[c_ptr, culled]);

        if let Some(m) = merge {
            ctx.end_guarded(m);
        }
        return Ok(());
    }

    match exp.target {
        Target::Null | Target::Unread => return Ok(()),
        Target::Position(0) => {
            let eff_guard = combine_bounds_guard(ctx, guard, flat, info.max_vertices);
            let merge = eff_guard.map(|g| ctx.begin_guarded(g).1);
            let var = ensure_position_var(ctx, info.max_vertices);
            let pos_el = ctx.outputs.iter().position(|o| o.kind == 3);
            if let [Some(v0), Some(v1), Some(v2), Some(v3)] = exp.values {
                let vals = [
                    ctx.u32_of(v0)?,
                    ctx.u32_of(v1)?,
                    ctx.u32_of(v2)?,
                    ctx.u32_of(v3)?,
                ];
                store_mesh_vector(ctx, var, flat, 9, &vals);
                if let Some(id) = pos_el {
                    ctx.outputs[id].usage |= 0xF;
                }
            } else {
                for ch in 0..4u8 {
                    let Some(v) = exp.values[usize::from(ch)] else {
                        continue;
                    };
                    let val_u32 = ctx.u32_of(v)?;
                    store_mesh_channel(ctx, var, flat, 9, 4, ch, val_u32);
                    if let Some(id) = pos_el {
                        ctx.outputs[id].usage |= 1 << ch;
                    }
                }
            }
            if let Some(m) = merge {
                ctx.end_guarded(m);
            }
            return Ok(());
        }
        Target::Position(n @ 1..=2) => {
            if ctx.outputs.iter().any(|o| matches!(o.kind, 4 | 5)) {
                return Err("render-target or viewport index exports");
            }
            let mut dists: Vec<usize> = (0..ctx.outputs.len())
                .filter(|&i| matches!(ctx.outputs[i].kind, 6 | 7))
                .collect();
            dists.sort_by_key(|&i| (ctx.outputs[i].kind, ctx.outputs[i].index));
            let mut flat_dists: Vec<(usize, u8, u8, u32)> = Vec::new();
            let mut clip_off = 0u32;
            let mut cull_off = 0u32;
            for &id in &dists {
                let kind = ctx.outputs[id].kind;
                for c in 0..ctx.outputs[id].cols {
                    let off = if kind == 6 {
                        let o = clip_off;
                        clip_off += 1;
                        o
                    } else {
                        let o = cull_off;
                        cull_off += 1;
                        o
                    };
                    flat_dists.push((id, kind, c, off));
                }
            }
            let eff_guard = combine_bounds_guard(ctx, guard, flat, info.max_vertices);
            let merge = eff_guard.map(|g| ctx.begin_guarded(g).1);
            let f32_ty = ctx.b.ty_f32();
            let ptr_f32 = ctx.b.ty_ptr(storage::OUTPUT, f32_ty);
            for ch in 0..4u8 {
                let Some(v) = exp.values[usize::from(ch)] else {
                    continue;
                };
                let k = usize::from(n - 1) * 4 + usize::from(ch);
                let Some(&(id, kind, col, idx_in_arr)) = flat_dists.get(k) else {
                    continue;
                };
                let count = if kind == 6 { clip_off } else { cull_off };
                let var = ensure_dist_var(ctx, kind, info.max_vertices, count);
                let val_u32 = ctx.u32_of(v)?;
                let val_f32 = ctx.as_f32(val_u32);
                let c_idx = ctx.b.const_u32(idx_in_arr);
                let ptr = ctx
                    .b
                    .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_f32, &[var, flat, c_idx]);
                ctx.b.emit(ctx.cur, op::STORE, &[ptr, val_f32]);
                ctx.outputs[id].usage |= 1 << col;
            }
            if let Some(m) = merge {
                ctx.end_guarded(m);
            }
            return Ok(());
        }
        Target::Position(_) => return Err("clip, cull or point-size exports"),
        Target::Param { usage, row } | Target::PrimitiveParam { usage, row } => {
            let primitive = matches!(exp.target, Target::PrimitiveParam { .. });
            let resolved_row = match usage {
                // The 2020 compiler leaves a mesh program's first entry zeroed.
                Usage::Other(0) if !primitive => unnamed_row(ctx),
                _ => Some(row),
            };
            let half_map = if primitive {
                HashMap::new()
            } else {
                super::lower_io::half_outputs(&ctx.native.io, &ctx.outputs)
            };
            let halves = resolved_row.and_then(|r| half_map.get(&r).map(|&h| (r, h)));

            let mut stores: Vec<(usize, u8, crate::ir::Value, Option<bool>)> = Vec::new();
            let sigs = if primitive { &ctx.prims } else { &ctx.outputs };

            if let Some((r, (pack2, _))) = halves {
                let packs: Vec<(u8, Option<u8>)> = half_map
                    .iter()
                    .filter(|(_, h)| h.0)
                    .map(|(&kr, h)| (kr, h.1))
                    .collect();
                for ch in 0..4u8 {
                    let Some(val) = exp.values[usize::from(ch)] else {
                        continue;
                    };
                    for high in [false, true] {
                        let h = 2 * ch + u8::from(high);
                        let src = if pack2 {
                            super::lower_io::packed_half(sigs, &packs, r, h)
                        } else {
                            (!high).then_some((r, ch))
                        };
                        let found = src.and_then(|(sr, sc)| {
                            if primitive {
                                sigs.iter().position(|o| {
                                    o.row == Some(u32::from(sr))
                                        && sc >= o.col
                                        && sc < o.col + o.cols
                                })
                            } else {
                                sigs.iter()
                                    .position(|o| {
                                        o.kind == 0
                                            && o.row == Some(u32::from(sr))
                                            && sc >= o.col
                                            && sc < o.col + o.cols
                                    })
                                    .or_else(|| {
                                        sigs.iter().position(|o| {
                                            matches!(o.kind, 6 | 7)
                                                && o.row == Some(u32::from(sr))
                                                && sc >= o.col
                                                && sc < o.col + o.cols
                                        })
                                    })
                            }
                        });
                        if let Some(id) = found {
                            let col = src.expect("found").1 - sigs[id].col;
                            stores.push((id, col, val, Some(high)));
                        }
                    }
                }
            } else {
                for ch in 0..4u8 {
                    let Some(val) = exp.values[usize::from(ch)] else {
                        continue;
                    };
                    let found = if primitive {
                        sigs.iter().position(|o| {
                            resolved_row.is_some_and(|r| o.row == Some(u32::from(r)))
                                && ch >= o.col
                                && ch < o.col + o.cols
                        })
                    } else {
                        sigs.iter()
                            .position(|o| {
                                o.kind == 0
                                    && resolved_row.is_some_and(|r| o.row == Some(u32::from(r)))
                                    && ch >= o.col
                                    && ch < o.col + o.cols
                            })
                            .or_else(|| {
                                sigs.iter().position(|o| {
                                    matches!(o.kind, 6 | 7)
                                        && resolved_row
                                            .is_some_and(|r| o.row == Some(u32::from(r)))
                                        && ch >= o.col
                                        && ch < o.col + o.cols
                                })
                            })
                    }
                    .map(|id| (id, ch - sigs[id].col));
                    if let Some((id, col)) = found {
                        stores.push((id, col, val, None));
                    }
                }
            }

            if stores.iter().any(|s| s.3.is_none() && sigs[s.0].half) {
                return Err("a 16-bit output the stage data does not mark");
            }

            let limit = if primitive {
                info.max_primitives
            } else {
                info.max_vertices
            };
            let eff_guard = combine_bounds_guard(ctx, guard, flat, limit);
            let merge = eff_guard.map(|g| ctx.begin_guarded(g).1);

            let mut i = 0;
            while i < stores.len() {
                let (id, col, value, half) = stores[i];
                if !primitive
                    && half.is_none()
                    && ctx.outputs[id].kind == 0
                    && (2..=4).contains(&ctx.outputs[id].cols)
                {
                    let cols = usize::from(ctx.outputs[id].cols);
                    if i + cols <= stores.len()
                        && (0..cols).all(|k| {
                            stores[i + k].0 == id
                                && stores[i + k].1 == k as u8
                                && stores[i + k].3.is_none()
                        })
                    {
                        let mut vals = Vec::with_capacity(cols);
                        for &(_, _, v, _) in &stores[i..i + cols] {
                            vals.push(ctx.u32_of(v)?);
                        }
                        ctx.outputs[id].usage |= (1u8 << cols) - 1;
                        let comp = ctx.outputs[id].comp;
                        let var = ctx
                            .io_output_vars
                            .get(&id)
                            .copied()
                            .ok_or("undeclared vertex output variable")?;
                        store_mesh_vector(ctx, var, flat, comp, &vals);
                        i += cols;
                        continue;
                    }
                }
                let mut x = ctx.u32_of(value)?;
                if let Some(high) = half {
                    let vec2_ty = ctx.b.ty_vec(ScalarTy::F32, 2);
                    let f32_ty = ctx.b.ty_f32();
                    let pair = ctx
                        .b
                        .emit_glsl(ctx.cur, glsl_op::UNPACK_HALF2X16, vec2_ty, &[x]);
                    let lane = u32::from(high);
                    let f = ctx
                        .b
                        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[pair, lane]);
                    x = ctx.as_u32(f);
                }
                if !primitive && matches!(ctx.outputs[id].kind, 6 | 7) {
                    ctx.outputs[id].usage |= 1 << col;
                    store_mesh_dist_channel(ctx, id, flat, col, x)?;
                    i += 1;
                    continue;
                }
                let (comp, cols, var) = if primitive {
                    ctx.prims[id].usage |= 1 << col;
                    let el = &ctx.prims[id];
                    let var = ctx
                        .io_prim_vars
                        .get(&id)
                        .copied()
                        .ok_or("undeclared primitive output variable")?;
                    let comp = match el.kind {
                        4 | 5 => 4,
                        10 => 1,
                        _ => el.comp,
                    };
                    (comp, el.cols, var)
                } else {
                    ctx.outputs[id].usage |= 1 << col;
                    let el = &ctx.outputs[id];
                    let var = ctx
                        .io_output_vars
                        .get(&id)
                        .copied()
                        .ok_or("undeclared vertex output variable")?;
                    (el.comp, el.cols, var)
                };
                store_mesh_channel(ctx, var, flat, comp, cols, col, x);
                i += 1;
            }

            if let Some(m) = merge {
                ctx.end_guarded(m);
            }
            return Ok(());
        }
        _ => return Err("unsupported mesh export target"),
    }
}

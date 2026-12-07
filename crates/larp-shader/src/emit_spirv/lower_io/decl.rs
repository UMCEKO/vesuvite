use super::*;

pub(in crate::emit_spirv) fn declare_stage_io(ctx: &mut LowerCtx<'_>) -> Result<(), &'static str> {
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

pub(super) fn declare_vs_inputs(ctx: &mut LowerCtx<'_>) {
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

pub(super) fn declare_vs_outputs(ctx: &mut LowerCtx<'_>) {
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

pub(super) fn declare_ps_inputs(ctx: &mut LowerCtx<'_>) {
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

pub(super) fn declare_ps_outputs(ctx: &mut LowerCtx<'_>) {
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

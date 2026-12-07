use super::*;

pub(super) fn load_barycentric_sval(
    ctx: &mut LowerCtx<'_>,
    block: super::super::types::BlockId,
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

pub(super) fn load_input_channel_u32(
    ctx: &mut LowerCtx<'_>,
    block: super::super::types::BlockId,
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

pub(super) fn load_vertex_channel_f32(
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

pub(super) fn eval_channel_with_add(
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

pub(super) fn eval_float_operand(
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

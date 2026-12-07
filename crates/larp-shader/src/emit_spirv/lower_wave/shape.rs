use super::*;

pub(super) fn prepare_shape_input(
    ctx: &mut LowerCtx<'_>,
    wave_op: Op,
    src: Value,
    mask: Value,
    ident: u32,
    prefix: Option<bool>,
) -> Result<(SpvId, bool), &'static str> {
    if ctx.mesh_info.is_some()
        && (prefix.is_some()
            || !matches!(
                wave_op,
                Op::MinU | Op::MaxU | Op::MinI | Op::MaxI | Op::MinF | Op::MaxF
            ))
    {
        return Err("a wave reduction in a mesh shader");
    }
    let m = *ctx
        .st
        .masks
        .get(&mask)
        .ok_or("a wave reduction's untracked mask")?;
    let on = ctx.eval_bool(m);
    let x = ctx.u32_of(src)?;
    let id = ctx.b.const_u32(ident);
    let u32_ty = ctx.b.ty_u32();
    let masked = ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[on, x, id]);
    if wave_op == Op::AddH {
        if prefix.is_some() {
            return Err("a wave prefix of an operation other than a sum");
        }
        return Ok((masked, true));
    }
    if prefix.is_some() && !matches!(wave_op, Op::AddU | Op::AddF) {
        return Err("a wave prefix of an operation other than a sum");
    }
    Ok((masked, false))
}

pub(super) fn emit_subgroup_shape(
    ctx: &mut LowerCtx<'_>,
    wave_op: Op,
    masked: SpvId,
    prefix: Option<bool>,
) -> (SpvId, SpvId, bool, bool) {
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM_ARITHMETIC);
    let u32_ty = ctx.b.ty_u32();
    let c = ctx.cur;
    let sg = ctx.b.const_u32(scope::SUBGROUP);
    let gop = match prefix {
        None => group_op::REDUCE,
        Some(true) => group_op::INCLUSIVE_SCAN,
        Some(false) => group_op::EXCLUSIVE_SCAN,
    };
    let is_float = matches!(wave_op, Op::AddF | Op::MinF | Op::MaxF);
    let is_signed = matches!(wave_op, Op::MinI | Op::MaxI);
    let (spv_op, ty, arg) = match wave_op {
        Op::AddU => (op::GROUP_NON_UNIFORM_I_ADD, u32_ty, masked),
        Op::AddF => (
            op::GROUP_NON_UNIFORM_F_ADD,
            ctx.b.ty_f32(),
            ctx.as_f32(masked),
        ),
        Op::MinU => (op::GROUP_NON_UNIFORM_U_MIN, u32_ty, masked),
        Op::MaxU => (op::GROUP_NON_UNIFORM_U_MAX, u32_ty, masked),
        Op::MinI => (
            op::GROUP_NON_UNIFORM_S_MIN,
            ctx.b.ty_i32(),
            ctx.as_i32(masked),
        ),
        Op::MaxI => (
            op::GROUP_NON_UNIFORM_S_MAX,
            ctx.b.ty_i32(),
            ctx.as_i32(masked),
        ),
        Op::MinF => (
            op::GROUP_NON_UNIFORM_F_MIN,
            ctx.b.ty_f32(),
            ctx.as_f32(masked),
        ),
        Op::MaxF => (
            op::GROUP_NON_UNIFORM_F_MAX,
            ctx.b.ty_f32(),
            ctx.as_f32(masked),
        ),
        Op::And => (op::GROUP_NON_UNIFORM_BITWISE_AND, u32_ty, masked),
        Op::Or => (op::GROUP_NON_UNIFORM_BITWISE_OR, u32_ty, masked),
        Op::Xor => (op::GROUP_NON_UNIFORM_BITWISE_XOR, u32_ty, masked),
        Op::AddH => unreachable!(),
    };
    let r = ctx.b.emit_res(c, spv_op, ty, &[sg, gop, arg]);
    (r, ty, is_float, is_signed)
}

pub(super) fn lower_shape(ctx: &mut LowerCtx<'_>, shape: Shape, own: bool) -> Result<SpvId, &'static str> {
    let (wave_op, src, mask, ident, prefix) = match shape {
        Shape::K(k) => return Ok(ctx.b.const_u32(k)),
        Shape::Value(v) => return ctx.u32_of(v),
        Shape::Masked(src, mask, ident) => {
            let m = *ctx
                .st
                .masks
                .get(&mask)
                .ok_or("a wave reduction's untracked mask")?;
            let on = ctx.eval_bool(m);
            let x = ctx.u32_of(src)?;
            let id = ctx.b.const_u32(ident);
            let u32_ty = ctx.b.ty_u32();
            return Ok(ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[on, x, id]));
        }
        Shape::ActiveF64(lo, hi, mask, high) => {
            return lower_active_f64_sum(ctx, lo, hi, mask, high);
        }
        Shape::Active(op_k, src, mask, ident) => (op_k, src, mask, ident, None),
        Shape::Prefix(op_k, src, mask, ident, inclusive) => {
            (op_k, src, mask, ident, Some(inclusive))
        }
    };
    let (masked, is_half) = prepare_shape_input(ctx, wave_op, src, mask, ident, prefix)?;
    if is_half {
        return lower_half_sum(ctx, masked);
    }
    let (mut r, ty, is_float, is_signed) = emit_subgroup_shape(ctx, wave_op, masked, prefix);
    if is_split_exchange(ctx)
        && !(own && prefix.is_none() && wave_op == Op::Or && !all_lanes(ctx, ctx.cur_ir))
    {
        if !all_lanes(ctx, ctx.cur_ir) {
            dxil_lower::need(ctx.cur_ir);
            return Err("a wave reduction where not every lane runs");
        }
        let mut c = ctx.cur;
        r = match prefix {
            Some(_) => {
                let (total, _, _, _) = emit_subgroup_shape(ctx, wave_op, masked, None);
                let tb = if is_float || is_signed {
                    ctx.as_u32(total)
                } else {
                    total
                };
                let (lo_u32, _) = exchange_halves(ctx, &mut c, tb);
                let lo = if is_float { ctx.as_f32(lo_u32) } else { lo_u32 };
                let cl = console_lane_in(ctx, c);
                let c32 = ctx.b.const_u32(32);
                let bool_ty = ctx.b.ty_bool();
                let upper = ctx
                    .b
                    .emit_res(c, op::U_GREATER_THAN_EQUAL, bool_ty, &[cl, c32]);
                let zero = if is_float {
                    ctx.b.const_f32(0)
                } else {
                    ctx.b.const_u32(0)
                };
                let add = ctx.b.emit_res(c, op::SELECT, ty, &[upper, lo, zero]);
                let add_op = if is_float { op::F_ADD } else { op::I_ADD };
                ctx.b.emit_res(c, add_op, ty, &[r, add])
            }
            None => {
                let rb = if is_float || is_signed {
                    ctx.as_u32(r)
                } else {
                    r
                };
                let (lo_u32, hi_u32) = exchange_halves(ctx, &mut c, rb);
                let (lo, hi) = if is_float {
                    (ctx.as_f32(lo_u32), ctx.as_f32(hi_u32))
                } else if is_signed {
                    (ctx.as_i32(lo_u32), ctx.as_i32(hi_u32))
                } else {
                    (lo_u32, hi_u32)
                };
                combine_pair(ctx, c, wave_op, ty, lo, hi)
            }
        };
    }
    Ok(if is_float || is_signed {
        ctx.as_u32(r)
    } else {
        r
    })
}

pub(super) fn f64_sum_local(
    ctx: &mut LowerCtx<'_>,
    lo: Value,
    hi: Value,
    mask: Value,
) -> Result<(SpvId, SpvId), &'static str> {
    if ctx.mesh_info.is_some() {
        return Err("a wave reduction in a mesh shader");
    }
    let m = *ctx
        .st
        .masks
        .get(&mask)
        .ok_or("a wave reduction's untracked mask")?;
    let on = ctx.eval_bool(m);
    let lo_v = ctx.u32_of(lo)?;
    let hi_v = ctx.u32_of(hi)?;
    let c = ctx.cur;
    let u32_ty = ctx.b.ty_u32();
    let uvec2_ty = ctx.b.ty_vec(ScalarTy::U32, 2);
    ctx.b.require_cap(cap::FLOAT64);
    let f64_ty = ctx.b.ty_f64();
    let z = ctx.b.const_u32(0);
    let lo_m = ctx.b.emit_res(c, op::SELECT, u32_ty, &[on, lo_v, z]);
    let hi_m = ctx.b.emit_res(c, op::SELECT, u32_ty, &[on, hi_v, z]);
    let pair = ctx
        .b
        .emit_res(c, op::COMPOSITE_CONSTRUCT, uvec2_ty, &[lo_m, hi_m]);
    let arg = ctx
        .b
        .emit_glsl(c, glsl_op::PACK_DOUBLE2X32, f64_ty, &[pair]);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM_ARITHMETIC);
    let sg = ctx.b.const_u32(scope::SUBGROUP);
    let sum = ctx.b.emit_res(
        c,
        op::GROUP_NON_UNIFORM_F_ADD,
        f64_ty,
        &[sg, group_op::REDUCE, arg],
    );
    let unpacked = ctx
        .b
        .emit_glsl(c, glsl_op::UNPACK_DOUBLE2X32, uvec2_ty, &[sum]);
    let r_lo = ctx
        .b
        .emit_res(c, op::COMPOSITE_EXTRACT, u32_ty, &[unpacked, 0]);
    let r_hi = ctx
        .b
        .emit_res(c, op::COMPOSITE_EXTRACT, u32_ty, &[unpacked, 1]);
    Ok((r_lo, r_hi))
}

pub(super) fn finish_f64_sum(
    ctx: &mut LowerCtx<'_>,
    at: BlockId,
    lo0: SpvId,
    lo1: SpvId,
    hi0: SpvId,
    hi1: SpvId,
    high: bool,
) -> SpvId {
    let u32_ty = ctx.b.ty_u32();
    let uvec2_ty = ctx.b.ty_vec(ScalarTy::U32, 2);
    let f64_ty = ctx.b.ty_f64();
    let p0 = ctx
        .b
        .emit_res(at, op::COMPOSITE_CONSTRUCT, uvec2_ty, &[lo0, hi0]);
    let p1 = ctx
        .b
        .emit_res(at, op::COMPOSITE_CONSTRUCT, uvec2_ty, &[lo1, hi1]);
    let d0 = ctx.b.emit_glsl(at, glsl_op::PACK_DOUBLE2X32, f64_ty, &[p0]);
    let d1 = ctx.b.emit_glsl(at, glsl_op::PACK_DOUBLE2X32, f64_ty, &[p1]);
    let total = ctx.b.emit_res(at, op::F_ADD, f64_ty, &[d0, d1]);
    let u = ctx
        .b
        .emit_glsl(at, glsl_op::UNPACK_DOUBLE2X32, uvec2_ty, &[total]);
    let r_lo = ctx.b.emit_res(at, op::COMPOSITE_EXTRACT, u32_ty, &[u, 0]);
    let r_hi = ctx.b.emit_res(at, op::COMPOSITE_EXTRACT, u32_ty, &[u, 1]);
    if high { r_hi } else { r_lo }
}

pub(super) fn lower_active_f64_sum(
    ctx: &mut LowerCtx<'_>,
    lo: Value,
    hi: Value,
    mask: Value,
    high: bool,
) -> Result<SpvId, &'static str> {
    let (r_lo, r_hi) = f64_sum_local(ctx, lo, hi, mask)?;
    if is_split_exchange(ctx) {
        if !all_lanes(ctx, ctx.cur_ir) {
            dxil_lower::need(ctx.cur_ir);
            return Err("a wave reduction where not every lane runs");
        }
        let mut c = ctx.cur;
        let ex = exchange_halves_batch(ctx, &mut c, &[r_lo, r_hi]);
        let ((lo0, lo1), (hi0, hi1)) = (ex[0], ex[1]);
        return Ok(finish_f64_sum(ctx, c, lo0, lo1, hi0, hi1, high));
    }
    Ok(if high { r_hi } else { r_lo })
}

pub(super) fn half_sum_local(ctx: &mut LowerCtx<'_>, x: SpvId) -> Result<(SpvId, bool), &'static str> {
    let threads = ctx
        .threads
        .ok_or("a wave sum of 16-bit floats outside compute")?;
    if threads.iter().product::<u32>() % 64 != 0 {
        return Err("a wave sum of 16-bit floats in a wave that is not full");
    }
    let (halves, steps) = match (&ctx.exchange, ctx.wave_size) {
        (Some((_, false, _)), _) => (true, 5u32),
        (None, Some(64)) if ctx.p.wave64 => (false, 6u32),
        (None, Some(32)) if ctx.p.wave64 && dxil_lower::local_waves() => (false, 5u32),
        _ => return Err("a wave sum of 16-bit floats on these waves"),
    };
    let every = if halves {
        all_lanes(ctx, ctx.cur_ir)
    } else if dxil_lower::local_waves() {
        true
    } else {
        dxil_lower::all_lane_blocks(ctx.st)
            .is_some_and(|all| all.get(ctx.cur_ir).copied().unwrap_or(false))
    };
    if !every {
        dxil_lower::need(ctx.cur_ir);
        return Err("a wave sum of 16-bit floats where not every lane runs");
    }
    let c = ctx.cur;
    let u32_ty = ctx.b.ty_u32();
    let mut sum = x;
    for step in 0..steps {
        let mask = ctx.b.const_u32(1u32 << step);
        let theirs = shuffle_xor(ctx, c, sum, mask);
        sum = add_f16_low(ctx, c, sum, theirs);
    }
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
    let sg = ctx.b.const_u32(scope::SUBGROUP);
    let c0 = ctx.b.const_u32(0);
    let first = ctx
        .b
        .emit_res(c, op::GROUP_NON_UNIFORM_BROADCAST, u32_ty, &[sg, x, c0]);
    let high_m = ctx.b.const_u32(0xFFFF_0000);
    let low_m = ctx.b.const_u32(0xFFFF);
    let first_hi = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[first, high_m]);
    let sum_lo = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[sum, low_m]);
    let mine = ctx
        .b
        .emit_res(c, op::BITWISE_OR, u32_ty, &[first_hi, sum_lo]);
    Ok((mine, halves))
}

pub(super) fn finish_half_sum(ctx: &mut LowerCtx<'_>, at: BlockId, lo: SpvId, hi: SpvId) -> SpvId {
    let u32_ty = ctx.b.ty_u32();
    let high_m = ctx.b.const_u32(0xFFFF_0000);
    let low_m = ctx.b.const_u32(0xFFFF);
    let total = add_f16_low(ctx, at, lo, hi);
    let total_lo = ctx.b.emit_res(at, op::BITWISE_AND, u32_ty, &[total, low_m]);
    let lo_hi = ctx.b.emit_res(at, op::BITWISE_AND, u32_ty, &[lo, high_m]);
    ctx.b
        .emit_res(at, op::BITWISE_OR, u32_ty, &[lo_hi, total_lo])
}

pub(super) fn lower_half_sum(ctx: &mut LowerCtx<'_>, x: SpvId) -> Result<SpvId, &'static str> {
    let (mine, halves) = half_sum_local(ctx, x)?;
    if !halves {
        return Ok(mine);
    }
    let mut c = ctx.cur;
    let (lo, hi) = exchange_halves(ctx, &mut c, mine);
    Ok(finish_half_sum(ctx, c, lo, hi))
}

pub(super) fn add_f16_low(ctx: &mut LowerCtx<'_>, at: BlockId, a: SpvId, b: SpvId) -> SpvId {
    let f32_ty = ctx.b.ty_f32();
    let vec2_f32 = ctx.b.ty_vec(ScalarTy::F32, 2);
    let u32_ty = ctx.b.ty_u32();
    let ua = ctx
        .b
        .emit_glsl(at, glsl_op::UNPACK_HALF2X16, vec2_f32, &[a]);
    let ub = ctx
        .b
        .emit_glsl(at, glsl_op::UNPACK_HALF2X16, vec2_f32, &[b]);
    let fa = ctx.b.emit_res(at, op::COMPOSITE_EXTRACT, f32_ty, &[ua, 0]);
    let fb = ctx.b.emit_res(at, op::COMPOSITE_EXTRACT, f32_ty, &[ub, 0]);
    let sum = ctx.b.emit_res(at, op::F_ADD, f32_ty, &[fa, fb]);
    if ctx.mode16 == Some(3) {
        let saved = ctx.cur;
        ctx.cur = at;
        let bits = super::super::lower_alu::f16_narrow(ctx, sum);
        ctx.cur = saved;
        return bits;
    }
    let z = ctx.b.const_f32(0);
    let pair = ctx
        .b
        .emit_res(at, op::COMPOSITE_CONSTRUCT, vec2_f32, &[sum, z]);
    ctx.b.emit_glsl(at, glsl_op::PACK_HALF2X16, u32_ty, &[pair])
}

pub(super) fn combine_pair(
    ctx: &mut LowerCtx<'_>,
    at: BlockId,
    wave_op: Op,
    ty: SpvId,
    lo: SpvId,
    hi: SpvId,
) -> SpvId {
    match wave_op {
        Op::AddU => ctx.b.emit_res(at, op::I_ADD, ty, &[lo, hi]),
        Op::AddF => ctx.b.emit_res(at, op::F_ADD, ty, &[lo, hi]),
        Op::Or => ctx.b.emit_res(at, op::BITWISE_OR, ty, &[lo, hi]),
        Op::And => ctx.b.emit_res(at, op::BITWISE_AND, ty, &[lo, hi]),
        Op::Xor => ctx.b.emit_res(at, op::BITWISE_XOR, ty, &[lo, hi]),
        Op::MinU => ctx.b.emit_glsl(at, glsl_op::U_MIN, ty, &[lo, hi]),
        Op::MaxU => ctx.b.emit_glsl(at, glsl_op::U_MAX, ty, &[lo, hi]),
        Op::MinI => ctx.b.emit_glsl(at, glsl_op::S_MIN, ty, &[lo, hi]),
        Op::MaxI => ctx.b.emit_glsl(at, glsl_op::S_MAX, ty, &[lo, hi]),
        Op::MinF => ctx.b.emit_glsl(at, glsl_op::N_MIN, ty, &[lo, hi]),
        Op::MaxF => ctx.b.emit_glsl(at, glsl_op::N_MAX, ty, &[lo, hi]),
        Op::AddH => unreachable!(),
    }
}

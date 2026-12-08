use super::*;

pub(super) fn apply_f32_out_mods(ctx: &mut LowerCtx<'_>, omod: u8, clamp: bool, mut f: SpvId) -> SpvId {
    if omod != 0 {
        let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(omod & 3)];
        let k = ctx.b.const_f32(factor.to_bits());
        f = bin_f32(ctx, op::F_MUL, f, k);
    }
    if clamp {
        let z = ctx.b.const_f32(0);
        let one = ctx.b.const_f32(1.0f32.to_bits());
        f = glsl_f32(ctx, glsl_op::N_CLAMP, &[f, z, one]);
    }
    f
}

pub(super) fn write_f(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    f: SpvId,
    guard: Option<SpvId>,
) -> Result<(), &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };
    let f = apply_f32_out_mods(ctx, v.omod, v.clamp, f);
    let Some(Operand::Vector { reg, .. }) = v.dst else {
        return Err("a float result outside a VGPR");
    };
    let reg = Reg::V(reg);
    match (guard, sdwa_dst(inst), inst.write(reg)) {
        (None, None, Some(new)) => {
            let x = ctx.as_u32(f);
            ctx.vals.insert(new, SVal::U32(x));
            ctx.floats.insert(new, f);
        }
        (Some(g), None, Some(new)) => {
            let old = match inst.read(reg) {
                Some(o) => match ctx.floats.get(&o).copied() {
                    Some(of) => of,
                    None => match ctx.u32_of(o) {
                        Ok(u) => ctx.as_f32(u),
                        Err(_) => ctx.b.const_f32(0),
                    },
                },
                None => ctx.b.const_f32(0),
            };
            let picked = sel_f32(ctx, g, f, old);
            let x = ctx.as_u32(picked);
            ctx.vals.insert(new, SVal::U32(x));
            ctx.floats.insert(new, picked);
        }
        _ => {
            let x = ctx.as_u32(f);
            write_u32(ctx, inst, reg, x, guard);
        }
    }
    Ok(())
}

pub(super) fn write_i(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    x: SpvId,
    guard: Option<SpvId>,
) -> Result<(), &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };
    if v.clamp || v.omod != 0 {
        return Err("integer output modifiers");
    }
    match v.dst {
        Some(Operand::Vector { reg, .. }) => write_u32(ctx, inst, Reg::V(reg), x, guard),
        Some(Operand::Scalar { code, .. }) => ctx.write(inst, Reg::S(code), SVal::U32(x)),
        _ => return Err("a result without a register"),
    }
    Ok(())
}

pub(super) fn write_u32(ctx: &mut LowerCtx<'_>, inst: &Inst, reg: Reg, x: SpvId, guard: Option<SpvId>) {
    let x = match (sdwa_dst(inst), reg) {
        (Some((sel, unused)), Reg::V(_)) => place_bits(ctx, inst, reg, x, sel, unused),
        _ => x,
    };
    ctx.write_guarded(inst, reg, x, guard);
}

pub(super) fn write_u64(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    val: SpvId,
    guard: Option<SpvId>,
) -> Result<(), &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };
    let Some(Operand::Vector { reg, .. }) = v.dst else {
        return Err("a 64-bit result");
    };
    let (lo, hi) = split64(ctx, val);
    ctx.write_guarded(inst, Reg::V(reg), lo, guard);
    ctx.write_guarded(inst, Reg::V(reg + 1), hi, guard);
    Ok(())
}

pub(super) fn write_f64(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    mut f: SpvId,
    guard: Option<SpvId>,
) -> Result<(), &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };
    let f64_ty = ctx.b.ty_f64();
    if v.omod != 0 {
        let factor = [1.0f64, 2.0, 4.0, 0.5][usize::from(v.omod & 3)];
        let k = ctx.b.const_f64(factor.to_bits());
        f = ctx.b.emit_res(ctx.cur, op::F_MUL, f64_ty, &[f, k]);
    }
    if v.clamp {
        let z = ctx.b.const_f64(0);
        let one = ctx.b.const_f64(1.0f64.to_bits());
        f = ctx
            .b
            .emit_glsl(ctx.cur, glsl_op::N_CLAMP, f64_ty, &[f, z, one]);
    }
    let Some(Operand::Vector { reg, .. }) = v.dst else {
        return Err("a 64-bit float result");
    };
    let v2u = ctx.b.ty_vec(ScalarTy::U32, 2);
    let pair = ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::UNPACK_DOUBLE2X32, v2u, &[f]);
    let u32_ty = ctx.b.ty_u32();
    let lo = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, u32_ty, &[pair, 0]);
    let hi = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, u32_ty, &[pair, 1]);
    ctx.write_guarded(inst, Reg::V(reg), lo, guard);
    ctx.write_guarded(inst, Reg::V(reg + 1), hi, guard);
    Ok(())
}

pub(super) fn write_half(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    x: SpvId,
    guard: Option<SpvId>,
) -> Result<(), &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };
    let Some(Operand::Vector { reg, .. }) = v.dst else {
        return Err("a 16-bit result outside a VGPR");
    };
    let mut high = v.opsel >> 3 & 1 != 0;
    let mut keep = true;
    if let Some(sd) = v.sdwa {
        match (sd.dst_sel, sd.dst_unused) {
            (4, 2) => {}
            (5, 2) => high = true,
            (4 | 6, _) => keep = false,
            (5, _) => (high, keep) = (true, false),
            _ => return Err("an SDWA destination of a 16-bit operation"),
        }
    }
    let old = match inst.read(Reg::V(reg)).map(|o| ctx.u32_of(o)) {
        Some(Ok(o)) if keep => o,
        _ => ctx.b.const_u32(0),
    };
    let k16 = ctx.b.const_u32(16);
    let low = ctx.b.const_u32(0xFFFF);
    let x = bin_u32(ctx, op::BITWISE_AND, x, low);
    let r = if high {
        let o = bin_u32(ctx, op::BITWISE_AND, old, low);
        let x = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, x, k16);
        bin_u32(ctx, op::BITWISE_OR, o, x)
    } else {
        let keep_hi = ctx.b.const_u32(0xFFFF_0000);
        let o = bin_u32(ctx, op::BITWISE_AND, old, keep_hi);
        bin_u32(ctx, op::BITWISE_OR, o, x)
    };
    ctx.write_guarded(inst, Reg::V(reg), r, guard);
    Ok(())
}

pub(super) fn lane_bits_for(ctx: &mut LowerCtx<'_>, inst: &Inst, r: SpvId) {
    let Fields::Valu(v) = &inst.fields else {
        return;
    };
    let code = if inst.name().starts_with("v_cmpx") {
        Some(EXEC)
    } else {
        match v.dst {
            Some(Operand::Scalar { code, .. }) => Some(code),
            _ => None,
        }
    };
    if let Some(lo) = code.and_then(|c| inst.write(Reg::S(c))) {
        ctx.lane_bits.insert(lo, r);
    }
    for &(_, w) in &inst.writes {
        ctx.vals
            .entry(w)
            .or_insert(SVal::Missing("a lane mask read as data"));
    }
}

pub(super) fn write_carry_out(ctx: &mut LowerCtx<'_>, inst: &Inst, carry: Option<Operand>, bit: SpvId) {
    if let Some(Operand::Scalar { code, .. }) = carry
        && let Some(w) = inst.write(Reg::S(code))
    {
        ctx.lane_bits.insert(w, bit);
    }
    for &(_, w) in &inst.writes {
        ctx.vals
            .entry(w)
            .or_insert(SVal::Missing("a lane mask read as data"));
    }
}

pub(super) fn read_mask_bit(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    oper: Option<&Operand>,
) -> Result<SpvId, &'static str> {
    let code = match oper {
        Some(&Operand::Scalar { code, .. }) => code,
        _ => return Err("a select on an untracked mask"),
    };
    let val = inst
        .read(Reg::S(code))
        .ok_or("a select on an untracked mask")?;
    if let Some(&m) = ctx.st.masks.get(&val) {
        return Ok(ctx.eval_bool(m));
    }
    if let Some(&b) = ctx.lane_bits.get(&val) {
        return Ok(b);
    }
    if ctx.local {
        return Err("a constant lane mask in a half-wave");
    }
    let lo = ctx
        .u32_of(val)
        .map_err(|_| "a select on an untracked mask")?;
    let lane = ctx.subgroup_lane_id();
    let word = if ctx.native.wave64
        && let Some(hi_v) = inst.read(Reg::S(code + 1))
        && let Ok(hi) = ctx.u32_of(hi_v)
    {
        let k32 = ctx.b.const_u32(32);
        let is_hi = cmp_u32(ctx, op::U_GREATER_THAN_EQUAL, lane, k32);
        sel_u32(ctx, is_hi, hi, lo)
    } else {
        lo
    };
    let k31 = ctx.b.const_u32(31);
    let idx = bin_u32(ctx, op::BITWISE_AND, lane, k31);
    let shifted = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, word, idx);
    let one = ctx.b.const_u32(1);
    let masked = bin_u32(ctx, op::BITWISE_AND, shifted, one);
    let zero = ctx.b.const_u32(0);
    Ok(cmp_u32(ctx, op::I_NOT_EQUAL, masked, zero))
}

pub(super) fn read_vcc_bit(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<SpvId, &'static str> {
    let val = inst.read(Reg::S(VCC)).ok_or("v_div_fmas without VCC")?;
    if let Some(&m) = ctx.st.masks.get(&val) {
        return Ok(ctx.eval_bool(m));
    }
    if let Some(&b) = ctx.lane_bits.get(&val) {
        return Ok(b);
    }
    Err("v_div_fmas without VCC")
}

pub(super) fn scc_in(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<SpvId, &'static str> {
    let v = inst.read(Reg::Scc).ok_or("an unread SCC")?;
    ctx.bool_of(v)
}

pub(super) fn set_opt(ctx: &mut LowerCtx<'_>, dst: Option<crate::ir::Value>, val: SVal) {
    if let Some(v) = dst {
        ctx.vals.insert(v, val);
    }
}

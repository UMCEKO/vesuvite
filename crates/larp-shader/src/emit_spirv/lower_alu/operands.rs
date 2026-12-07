use super::*;

pub(super) fn operand(ctx: &mut LowerCtx<'_>, inst: &Inst, oper: &Operand) -> Result<SpvId, &'static str> {
    match *oper {
        Operand::Scalar { code: NULL, .. } => Ok(ctx.b.const_u32(0)),
        Operand::Scalar { code, .. } => {
            let v = inst.read(Reg::S(code)).ok_or("an unread operand")?;
            ctx.u32_of(v)
        }
        Operand::Vector { reg, .. } => {
            let v = inst.read(Reg::V(reg)).ok_or("an unread operand")?;
            ctx.u32_of(v)
        }
        Operand::Const(c) => ctx
            .inline_const(c)
            .ok_or("a special operand (vccz, execz, scc, lds_direct)"),
        Operand::Literal(x) => Ok(ctx.b.const_u32(x)),
        Operand::Attr { .. } => Err("an attribute operand"),
    }
}

pub(super) fn inline_f16(c: u8) -> u32 {
    [
        0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
    ][usize::from(c - 240)]
}

pub(super) fn f16_operand(ctx: &mut LowerCtx<'_>, inst: &Inst, oper: &Operand) -> Result<SpvId, &'static str> {
    match *oper {
        Operand::Const(c @ 240..=248) => Ok(ctx.b.const_u32(inline_f16(c))),
        _ => operand(ctx, inst, oper),
    }
}

pub(super) fn sdwa_src(inst: &Inst, k: usize) -> Option<(u8, bool)> {
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    let s = v.sdwa?;
    let sel = *s.src_sel.get(k)?;
    let sext = s.sext >> k & 1 != 0;
    (sel < 6).then_some((sel, sext))
}

pub(super) fn sdwa_dst(inst: &Inst) -> Option<(u8, u8)> {
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    let s = v.sdwa?;
    (s.dst_sel < 6).then_some((s.dst_sel, s.dst_unused))
}

pub(super) fn select_bits(ctx: &mut LowerCtx<'_>, x: SpvId, sel: u8, sext: bool) -> SpvId {
    let (width, at) = if sel < 4 {
        (8u32, 8 * u32::from(sel))
    } else {
        (16, 16 * u32::from(sel - 4))
    };
    let left = ctx.b.const_u32(32 - width - at);
    let t = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, x, left);
    let right = ctx.b.const_u32(32 - width);
    let opc = if sext {
        op::SHIFT_RIGHT_ARITHMETIC
    } else {
        op::SHIFT_RIGHT_LOGICAL
    };
    bin_u32(ctx, opc, t, right)
}

pub(super) fn place_bits(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    reg: Reg,
    x: SpvId,
    sel: u8,
    unused: u8,
) -> SpvId {
    let (width, at) = if sel < 4 {
        (8u32, 8 * u32::from(sel))
    } else {
        (16, 16 * u32::from(sel - 4))
    };
    let left = ctx.b.const_u32(32 - width);
    let t = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, x, left);
    let right = ctx.b.const_u32(32 - width - at);
    if unused == 1 {
        return bin_u32(ctx, op::SHIFT_RIGHT_ARITHMETIC, t, right);
    }
    let field = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, t, right);
    if unused != 2 {
        return field;
    }
    let old = match inst.read(reg).map(|o| ctx.u32_of(o)) {
        Some(Ok(o)) => o,
        _ => ctx.b.const_u32(0),
    };
    let keep = ctx.b.const_u32(!((((1u64 << width) - 1) as u32) << at));
    let old = bin_u32(ctx, op::BITWISE_AND, old, keep);
    bin_u32(ctx, op::BITWISE_OR, old, field)
}

pub(super) fn src(ctx: &mut LowerCtx<'_>, inst: &Inst, k: usize) -> Result<SpvId, &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };
    let oper = *v.src.get(k).ok_or("a missing operand")?;
    if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 {
        return Err("integer operand modifiers");
    }
    if k == 0
        && let Some(x) = ctx.src0
    {
        return Ok(x);
    }
    let x = operand(ctx, inst, &oper)?;
    Ok(match sdwa_src(inst, k) {
        Some((sel, sext)) => select_bits(ctx, x, sel, sext),
        None => x,
    })
}

pub(super) fn fsrc(ctx: &mut LowerCtx<'_>, inst: &Inst, k: usize) -> Result<SpvId, &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };
    let oper = *v.src.get(k).ok_or("a missing operand")?;
    let selected = sdwa_src(inst, k);
    let mut f = match oper {
        _ if selected.is_some() => {
            let (sel, sext) = selected.expect("checked");
            let x = operand(ctx, inst, &oper)?;
            let x = select_bits(ctx, x, sel, sext);
            ctx.as_f32(x)
        }
        _ if k == 0 && ctx.src0.is_some() => {
            let x = ctx.src0.expect("checked");
            ctx.as_f32(x)
        }
        Operand::Vector { reg, .. } | Operand::Scalar { code: reg, .. }
            if !matches!(oper, Operand::Scalar { code: NULL, .. }) =>
        {
            let r = if matches!(oper, Operand::Vector { .. }) {
                Reg::V(reg)
            } else {
                Reg::S(reg)
            };
            let val = inst.read(r).ok_or("an unread operand")?;
            match ctx.floats.get(&val).copied() {
                Some(f) => f,
                None => {
                    let x = ctx.u32_of(val)?;
                    ctx.as_f32(x)
                }
            }
        }
        _ => {
            let x = operand(ctx, inst, &oper)?;
            ctx.as_f32(x)
        }
    };
    if v.abs >> k & 1 != 0 {
        f = glsl_f32(ctx, glsl_op::F_ABS, &[f]);
    }
    if v.neg >> k & 1 != 0 {
        let f32_ty = ctx.b.ty_f32();
        f = ctx.b.emit_res(ctx.cur, op::F_NEGATE, f32_ty, &[f]);
    }
    Ok(f)
}

pub(super) fn same_fsrc(ctx: &LowerCtx<'_>, inst: &Inst, j: usize, k: usize) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    let replaced = |i: usize| i == 0 && ctx.src0.is_some();
    let mods = |i: usize| (v.abs >> i & 1, v.neg >> i & 1);
    v.src.get(j).is_some()
        && v.src.get(j) == v.src.get(k)
        && !replaced(j)
        && !replaced(k)
        && sdwa_src(inst, j) == sdwa_src(inst, k)
        && mods(j) == mods(k)
}

pub(super) fn half_src(ctx: &mut LowerCtx<'_>, inst: &Inst, k: usize) -> Result<SpvId, &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };
    let oper = *v.src.get(k).ok_or("a missing operand")?;
    let mut high = v.opsel >> k & 1 != 0;
    if let Some(sd) = v.sdwa {
        match sd.src_sel.get(k).copied().unwrap_or(6) {
            4 | 6 => {}
            5 => high = true,
            _ => return Err("a byte select on a 16-bit operation"),
        }
    }
    let x = match ctx.src0 {
        Some(x) if k == 0 => x,
        _ => f16_operand(ctx, inst, &oper)?,
    };
    let x = if high {
        let k16 = ctx.b.const_u32(16);
        bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, x, k16)
    } else {
        x
    };
    let m = ctx.b.const_u32(0xFFFF);
    Ok(bin_u32(ctx, op::BITWISE_AND, x, m))
}

pub(super) fn half_fsrc(ctx: &mut LowerCtx<'_>, inst: &Inst, k: usize) -> Result<SpvId, &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };
    let h = half_src(ctx, inst, k)?;
    let mut f = f16_to_f32(ctx, h);
    if v.abs >> k & 1 != 0 {
        f = glsl_f32(ctx, glsl_op::F_ABS, &[f]);
    }
    if v.neg >> k & 1 != 0 {
        let f32_ty = ctx.b.ty_f32();
        f = ctx.b.emit_res(ctx.cur, op::F_NEGATE, f32_ty, &[f]);
    }
    Ok(f)
}

pub(super) fn packed_src(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    k: usize,
    high: bool,
    float: bool,
) -> Result<SpvId, &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };
    let oper = *v.src.get(k).ok_or("a missing operand")?;
    let sel = if high { v.opsel_hi } else { v.opsel } >> k & 1 != 0;
    let x = if float {
        f16_operand(ctx, inst, &oper)?
    } else {
        operand(ctx, inst, &oper)?
    };
    let x = if sel {
        let k16 = ctx.b.const_u32(16);
        bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, x, k16)
    } else {
        x
    };
    let m = ctx.b.const_u32(0xFFFF);
    Ok(bin_u32(ctx, op::BITWISE_AND, x, m))
}

pub(super) fn src64(ctx: &mut LowerCtx<'_>, inst: &Inst, k: usize) -> Result<SpvId, &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };
    if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 || v.sdwa.is_some() || v.dpp.is_some() {
        return Err("64-bit operand modifiers");
    }
    ctx.b.require_cap(cap::INT64);
    let oper = *v.src.get(k).ok_or("a missing operand")?;
    let pair = |c: &mut LowerCtx<'_>, r0: Reg, r1: Reg| -> Result<SpvId, &'static str> {
        let lo = c.u32_of(inst.read(r0).ok_or("an unread operand")?)?;
        let hi = c.u32_of(inst.read(r1).ok_or("an unread operand")?)?;
        Ok(join64(c, lo, hi))
    };
    match oper {
        Operand::Vector { reg, .. } => pair(ctx, Reg::V(reg), Reg::V(reg + 1)),
        Operand::Scalar { code, .. } if code != NULL => pair(ctx, Reg::S(code), Reg::S(code + 1)),
        Operand::Const(c @ 128..=208) => {
            let x = crate::resource::inline(c).ok_or("a special operand")?;
            Ok(ctx.b.const_u64(i64::from(x as i32) as u64))
        }
        _ => {
            let x = operand(ctx, inst, &oper)?;
            let u64_ty = ctx.b.ty_u64();
            Ok(ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[x]))
        }
    }
}

pub(super) fn f64_pair(ctx: &mut LowerCtx<'_>, inst: &Inst, k: usize) -> Result<(SpvId, SpvId), &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };
    if v.sdwa.is_some() || v.dpp.is_some() {
        return Err("64-bit operand modifiers");
    }
    let oper = *v.src.get(k).ok_or("a missing operand")?;
    let pair = |c: &mut LowerCtx<'_>, r0: Reg, r1: Reg| -> Result<(SpvId, SpvId), &'static str> {
        let lo = c.u32_of(inst.read(r0).ok_or("an unread operand")?)?;
        let hi = c.u32_of(inst.read(r1).ok_or("an unread operand")?)?;
        Ok((lo, hi))
    };
    let (lo, mut hi) = match oper {
        Operand::Vector { reg, .. } => pair(ctx, Reg::V(reg), Reg::V(reg + 1))?,
        Operand::Scalar { code, .. } if code != NULL => pair(ctx, Reg::S(code), Reg::S(code + 1))?,
        Operand::Const(128) => (ctx.b.const_u32(0), ctx.b.const_u32(0)),
        Operand::Const(c @ 240..=248) => {
            const INLINE_F64: [f64; 9] = [
                0.5,
                -0.5,
                1.0,
                -1.0,
                2.0,
                -2.0,
                4.0,
                -4.0,
                1.0 / std::f64::consts::TAU,
            ];
            let bits = INLINE_F64[usize::from(c - 240)].to_bits();
            (
                ctx.b.const_u32(bits as u32),
                ctx.b.const_u32((bits >> 32) as u32),
            )
        }
        Operand::Literal(x) => (ctx.b.const_u32(0), ctx.b.const_u32(x)),
        _ => return Err("a 64-bit float operand"),
    };
    if v.abs >> k & 1 != 0 {
        let mask = ctx.b.const_u32(0x7FFF_FFFF);
        hi = bin_u32(ctx, op::BITWISE_AND, hi, mask);
    }
    if v.neg >> k & 1 != 0 {
        let sign = ctx.b.const_u32(0x8000_0000);
        hi = bin_u32(ctx, op::BITWISE_XOR, hi, sign);
    }
    Ok((lo, hi))
}

pub(super) fn f64_src(ctx: &mut LowerCtx<'_>, inst: &Inst, k: usize) -> Result<SpvId, &'static str> {
    let (lo, hi) = f64_pair(ctx, inst, k)?;
    let v2u = ctx.b.ty_vec(ScalarTy::U32, 2);
    let vec = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, v2u, &[lo, hi]);
    let f64_ty = ctx.b.ty_f64();
    Ok(ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::PACK_DOUBLE2X32, f64_ty, &[vec]))
}

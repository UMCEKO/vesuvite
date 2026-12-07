use super::*;

pub(super) fn lower_perm_b32(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<SpvId, &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };
    let const_sel = match v.src.get(2) {
        Some(&Operand::Literal(x)) => Some(x),
        Some(&Operand::Const(k)) => crate::resource::inline(k),
        _ => None,
    };
    let a = src(ctx, inst, 0)?;
    let b = src(ctx, inst, 1)?;
    let mut r = ctx.b.const_u32(0);
    if let Some(sel) = const_sel {
        for i in 0..4u32 {
            let pick = sel >> (8 * i) & 0xFF;
            let byte = match pick {
                0..=7 => {
                    let (word, n) = if pick < 4 { (b, pick) } else { (a, pick - 4) };
                    let sh = ctx.b.const_u32(8 * n);
                    let t = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, word, sh);
                    let ff = ctx.b.const_u32(0xFF);
                    bin_u32(ctx, op::BITWISE_AND, t, ff)
                }
                8..=11 => {
                    let word = if pick < 10 { b } else { a };
                    let bit = if pick % 2 == 0 { 15 } else { 31 };
                    let left = ctx.b.const_u32(31 - bit);
                    let t = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, word, left);
                    let k31 = ctx.b.const_u32(31);
                    let t = bin_u32(ctx, op::SHIFT_RIGHT_ARITHMETIC, t, k31);
                    let ff = ctx.b.const_u32(0xFF);
                    bin_u32(ctx, op::BITWISE_AND, t, ff)
                }
                12 => continue,
                _ => ctx.b.const_u32(0xFF),
            };
            let at = ctx.b.const_u32(8 * i);
            let byte = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, byte, at);
            r = bin_u32(ctx, op::BITWISE_OR, r, byte);
        }
        return Ok(r);
    }
    let sv = src(ctx, inst, 2)?;
    let ff = ctx.b.const_u32(0xFF);
    let four = ctx.b.const_u32(4);
    let three = ctx.b.const_u32(3);
    let zero = ctx.b.const_u32(0);
    let k12 = ctx.b.const_u32(12);
    let k31 = ctx.b.const_u32(31);
    for i in 0..4u32 {
        let sh = ctx.b.const_u32(8 * i);
        let sel_sh = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, sv, sh);
        let sel = bin_u32(ctx, op::BITWISE_AND, sel_sh, ff);
        let sel_hi = bin_u32(ctx, op::BITWISE_AND, sel, four);
        let high = cmp_u32(ctx, op::I_NOT_EQUAL, sel_hi, zero);
        let word = sel_u32(ctx, high, a, b);
        let idx = bin_u32(ctx, op::BITWISE_AND, sel, three);
        let bits = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, idx, three);
        let x = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, word, bits);
        let mut byte = bin_u32(ctx, op::BITWISE_AND, x, ff);
        for (n, word_s, bit) in [(8u32, b, 15u32), (9, b, 31), (10, a, 15), (11, a, 31)] {
            let left = ctx.b.const_u32(31 - bit);
            let t = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, word_s, left);
            let t = bin_u32(ctx, op::SHIFT_RIGHT_ARITHMETIC, t, k31);
            let t = bin_u32(ctx, op::BITWISE_AND, t, ff);
            let kn = ctx.b.const_u32(n);
            let is = cmp_u32(ctx, op::I_EQUAL, sel, kn);
            byte = sel_u32(ctx, is, t, byte);
        }
        let is12 = cmp_u32(ctx, op::I_EQUAL, sel, k12);
        byte = sel_u32(ctx, is12, zero, byte);
        let above = cmp_u32(ctx, op::U_GREATER_THAN, sel, k12);
        byte = sel_u32(ctx, above, ff, byte);
        let byte = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, byte, sh);
        r = bin_u32(ctx, op::BITWISE_OR, r, byte);
    }
    Ok(r)
}

pub(super) fn lower_qsad(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId, c64: SpvId) -> SpvId {
    let u64_ty = ctx.b.ty_u64();
    let u32_ty = ctx.b.ty_u32();
    let m16 = ctx.b.const_u32(0xFFFF);
    let mut out = ctx.b.const_u64(0);
    for k in 0..4u32 {
        let a_sh = ctx.b.const_u64(u64::from(k * 8));
        let a_word64 = ctx
            .b
            .emit_res(ctx.cur, op::SHIFT_RIGHT_LOGICAL, u64_ty, &[a, a_sh]);
        let a_word = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u32_ty, &[a_word64]);
        let sad = sad_bytes(ctx, a_word, b, true);
        let c_sh = ctx.b.const_u64(u64::from(k * 16));
        let c_word64 = ctx
            .b
            .emit_res(ctx.cur, op::SHIFT_RIGHT_LOGICAL, u64_ty, &[c64, c_sh]);
        let c_word = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u32_ty, &[c_word64]);
        let c_word = bin_u32(ctx, op::BITWISE_AND, c_word, m16);
        let sum = bin_u32(ctx, op::I_ADD, sad, c_word);
        let sum = bin_u32(ctx, op::BITWISE_AND, sum, m16);
        let sum64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[sum]);
        let placed = ctx
            .b
            .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u64_ty, &[sum64, c_sh]);
        out = ctx
            .b
            .emit_res(ctx.cur, op::BITWISE_OR, u64_ty, &[out, placed]);
    }
    out
}

pub(super) fn sad_bytes(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId, masked: bool) -> SpvId {
    let ff = ctx.b.const_u32(0xFF);
    let zero = ctx.b.const_u32(0);
    let mut sum = zero;
    for i in 0..4u32 {
        let sh = ctx.b.const_u32(i * 8);
        let a_sh = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, a, sh);
        let ba = bin_u32(ctx, op::BITWISE_AND, a_sh, ff);
        let b_sh = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, b, sh);
        let bb = bin_u32(ctx, op::BITWISE_AND, b_sh, ff);
        let mut d = uabs_diff(ctx, ba, bb);
        if masked {
            let is_z = cmp_u32(ctx, op::I_EQUAL, bb, zero);
            d = sel_u32(ctx, is_z, zero, d);
        }
        sum = bin_u32(ctx, op::I_ADD, sum, d);
    }
    sum
}

pub(super) fn uabs_diff(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId) -> SpvId {
    let hi = glsl_u32(ctx, glsl_op::U_MAX, &[a, b]);
    let lo = glsl_u32(ctx, glsl_op::U_MIN, &[a, b]);
    bin_u32(ctx, op::I_SUB, hi, lo)
}

pub(super) fn sop_src32(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    name: &'static str,
    dst: &Option<Operand>,
    src: &[Operand],
    k: usize,
) -> Result<SpvId, &'static str> {
    if k == 0 && matches!(name, "s_addk_i32" | "s_mulk_i32") {
        let d = dst.as_ref().ok_or("a missing operand")?;
        return operand(ctx, inst, d);
    }
    let oper = src.get(k).ok_or("a missing operand")?;
    operand(ctx, inst, oper)
}

pub(super) fn sop_half(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    src: &[Operand],
    k: usize,
    h: u8,
) -> Result<SpvId, &'static str> {
    match src.get(k) {
        Some(&Operand::Scalar { code, .. }) if code != NULL => {
            let v = inst.read(Reg::S(code + h)).ok_or("an unread operand")?;
            ctx.u32_of(v)
        }
        Some(oper) if h == 0 => operand(ctx, inst, oper),
        Some(Operand::Const(c)) => {
            let x = crate::resource::inline(*c).ok_or("a special operand")?;
            Ok(ctx.b.const_u32(if (x as i32) < 0 { u32::MAX } else { 0 }))
        }
        _ => Ok(ctx.b.const_u32(0)),
    }
}

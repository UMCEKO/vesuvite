use super::*;

pub(super) fn lower_div_scale_f32(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    guard: Option<SpvId>,
) -> Result<(), &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };
    let a = fsrc(ctx, inst, 0)?;
    let den = fsrc(ctx, inst, 1)?;
    let num = fsrc(ctx, inst, 2)?;
    let ai = ctx.as_u32(a);
    let di = ctx.as_u32(den);
    let ni = ctx.as_u32(num);
    let k23 = ctx.b.const_u32(23);
    let k255 = ctx.b.const_u32(0xFF);
    let kabs = ctx.b.const_u32(0x7FFF_FFFF);
    let zero = ctx.b.const_u32(0);
    let k232 = ctx.b.const_u32(232);
    let k96 = ctx.b.const_u32(96);
    let exp_of = |c: &mut LowerCtx<'_>, x: SpvId| {
        let s = bin_u32(c, op::SHIFT_RIGHT_LOGICAL, x, k23);
        bin_u32(c, op::BITWISE_AND, s, k255)
    };
    let e1 = exp_of(ctx, ni);
    let e2 = exp_of(ctx, di);
    let n_abs = bin_u32(ctx, op::BITWISE_AND, ni, kabs);
    let d_abs = bin_u32(ctx, op::BITWISE_AND, di, kabs);
    let z1 = cmp_u32(ctx, op::I_EQUAL, n_abs, zero);
    let z2 = cmp_u32(ctx, op::I_EQUAL, d_abs, zero);
    let any_zero = bin_bool(ctx, op::LOGICAL_OR, z1, z2);
    let s1 = cmp_u32(ctx, op::I_EQUAL, e1, k255);
    let s2 = cmp_u32(ctx, op::I_EQUAL, e2, k255);
    let s12 = bin_bool(ctx, op::LOGICAL_OR, s1, s2);
    let special = bin_bool(ctx, op::LOGICAL_OR, s12, any_zero);
    let is_den = cmp_u32(ctx, op::I_EQUAL, ai, di);
    let diff = bin_u32(ctx, op::I_SUB, e2, e1);
    let den_tiny = cmp_u32(ctx, op::U_LESS_THAN_EQUAL, e2, k23);
    let den_huge = cmp_u32(ctx, op::U_GREATER_THAN_EQUAL, e2, k232);
    let num_tiny_exp = cmp_u32(ctx, op::U_LESS_THAN_EQUAL, e1, k23);
    let num_huge = cmp_u32(ctx, op::U_GREATER_THAN_EQUAL, e1, k232);
    let num_gap = cmp_u32(ctx, op::S_GREATER_THAN_EQUAL, diff, k96);
    let not_dh = not_bool(ctx, den_huge);
    let num_gap = bin_bool(ctx, op::LOGICAL_AND, num_gap, not_dh);
    let num_tiny = bin_bool(ctx, op::LOGICAL_OR, num_tiny_exp, num_gap);
    let up_raw = sel_bool(ctx, is_den, den_tiny, num_tiny);
    let dn_raw = sel_bool(ctx, is_den, den_huge, num_huge);
    let not_special = not_bool(ctx, special);
    let up = bin_bool(ctx, op::LOGICAL_AND, up_raw, not_special);
    let dn = bin_bool(ctx, op::LOGICAL_AND, dn_raw, not_special);
    let x_tiny = bin_bool(ctx, op::LOGICAL_NOT_EQUAL, den_tiny, num_tiny);
    let x_huge = bin_bool(ctx, op::LOGICAL_NOT_EQUAL, den_huge, num_huge);
    let uncancelled = bin_bool(ctx, op::LOGICAL_OR, x_tiny, x_huge);
    let flag_raw = sel_bool(ctx, is_den, uncancelled, up_raw);
    let flag = bin_bool(ctx, op::LOGICAL_AND, flag_raw, not_special);
    let k_up = ctx.b.const_f32(0x5F80_0000);
    let k_dn = ctx.b.const_f32(0x1F80_0000);
    let a_up = bin_f32(ctx, op::F_MUL, a, k_up);
    let a_dn = bin_f32(ctx, op::F_MUL, a, k_dn);
    let r = sel_f32(ctx, dn, a_dn, a);
    let r = sel_f32(ctx, up, a_up, r);
    let qnan = ctx.b.const_f32(0x7FC0_0000);
    let r = sel_f32(ctx, any_zero, qnan, r);
    write_f(ctx, inst, r, guard)?;
    write_carry_out(ctx, inst, v.carry, flag);
    Ok(())
}

pub(super) fn lower_div_fmas_f32(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    guard: Option<SpvId>,
) -> Result<(), &'static str> {
    let a = fsrc(ctx, inst, 0)?;
    let b = fsrc(ctx, inst, 1)?;
    let c = fsrc(ctx, inst, 2)?;
    let vcc = read_vcc_bit(ctx, inst)?;
    let tmp = glsl_f32(ctx, glsl_op::FMA, &[a, b, c]);
    let ci = ctx.as_u32(c);
    let k23 = ctx.b.const_u32(23);
    let k255 = ctx.b.const_u32(0xFF);
    let k128 = ctx.b.const_u32(128);
    let sh = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, ci, k23);
    let exp = bin_u32(ctx, op::BITWISE_AND, sh, k255);
    let exp_ge = cmp_u32(ctx, op::U_GREATER_THAN_EQUAL, exp, k128);
    let k_up = ctx.b.const_f32(0x5F80_0000);
    let k_dn = ctx.b.const_f32(0x1F80_0000);
    let scale = sel_f32(ctx, exp_ge, k_up, k_dn);
    let scaled = bin_f32(ctx, op::F_MUL, tmp, scale);
    let r = sel_f32(ctx, vcc, scaled, tmp);
    write_f(ctx, inst, r, guard)
}

pub(super) fn lower_div_fixup_f32(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    guard: Option<SpvId>,
) -> Result<(), &'static str> {
    let q = fsrc(ctx, inst, 0)?;
    let den = fsrc(ctx, inst, 1)?;
    let num = fsrc(ctx, inst, 2)?;
    let rf = div_fixup_f32_val(ctx, q, den, num);
    write_f(ctx, inst, rf, guard)
}

pub(super) fn div_fixup_f32_val(ctx: &mut LowerCtx<'_>, q: SpvId, den: SpvId, num: SpvId) -> SpvId {
    let qi = ctx.as_u32(q);
    let di = ctx.as_u32(den);
    let ni = ctx.as_u32(num);
    let ksign = ctx.b.const_u32(0x8000_0000);
    let kabs = ctx.b.const_u32(0x7FFF_FFFF);
    let kinf = ctx.b.const_u32(0x7F80_0000);
    let kqnan_bit = ctx.b.const_u32(0x0040_0000);
    let kneg_qnan = ctx.b.const_u32(0xFFC0_0000);
    let zero = ctx.b.const_u32(0);
    let sign_xor = bin_u32(ctx, op::BITWISE_XOR, ni, di);
    let sign = bin_u32(ctx, op::BITWISE_AND, sign_xor, ksign);
    let q_abs = bin_u32(ctx, op::BITWISE_AND, qi, kabs);
    let d_abs = bin_u32(ctx, op::BITWISE_AND, di, kabs);
    let n_abs = bin_u32(ctx, op::BITWISE_AND, ni, kabs);
    let q_nan = cmp_u32(ctx, op::U_GREATER_THAN, q_abs, kinf);
    let d_nan = cmp_u32(ctx, op::U_GREATER_THAN, d_abs, kinf);
    let n_nan = cmp_u32(ctx, op::U_GREATER_THAN, n_abs, kinf);
    let d_inf = cmp_u32(ctx, op::I_EQUAL, d_abs, kinf);
    let n_inf = cmp_u32(ctx, op::I_EQUAL, n_abs, kinf);
    let d_zero = cmp_u32(ctx, op::I_EQUAL, d_abs, zero);
    let n_zero = cmp_u32(ctx, op::I_EQUAL, n_abs, zero);
    let both_inf = bin_bool(ctx, op::LOGICAL_AND, n_inf, d_inf);
    let both_zero = bin_bool(ctx, op::LOGICAL_AND, n_zero, d_zero);
    let invalid = bin_bool(ctx, op::LOGICAL_OR, both_inf, both_zero);
    let make_inf = bin_bool(ctx, op::LOGICAL_OR, n_inf, d_zero);
    let make_zero = bin_bool(ctx, op::LOGICAL_OR, d_inf, n_zero);
    let signed_q = bin_u32(ctx, op::BITWISE_OR, sign, q_abs);
    let signed_inf = bin_u32(ctx, op::BITWISE_OR, sign, kinf);
    let n_qnan = bin_u32(ctx, op::BITWISE_OR, ni, kqnan_bit);
    let d_qnan = bin_u32(ctx, op::BITWISE_OR, di, kqnan_bit);
    let r = sel_u32(ctx, q_nan, signed_inf, signed_q);
    let r = sel_u32(ctx, make_zero, sign, r);
    let r = sel_u32(ctx, make_inf, signed_inf, r);
    let r = sel_u32(ctx, invalid, kneg_qnan, r);
    let r = sel_u32(ctx, d_nan, d_qnan, r);
    let r = sel_u32(ctx, n_nan, n_qnan, r);
    ctx.as_f32(r)
}

use super::*;

pub(super) fn f16_bits(ctx: &mut LowerCtx<'_>, f: SpvId, rtz: bool) -> SpvId {
    let x = ctx.as_u32(f);
    let k13 = ctx.b.const_u32(13);
    let k16 = ctx.b.const_u32(16);
    let k31 = ctx.b.const_u32(31);
    let t = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, x, k16);
    let m_sign = ctx.b.const_u32(0x8000);
    let sign = bin_u32(ctx, op::BITWISE_AND, t, m_sign);
    let m_abs = ctx.b.const_u32(0x7FFF_FFFF);
    let a = bin_u32(ctx, op::BITWISE_AND, x, m_abs);
    let bias = ctx.b.const_u32(0x3800_0000);
    let rebased = bin_u32(ctx, op::I_SUB, a, bias);
    let normal = if rtz {
        bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, rebased, k13)
    } else {
        let one = ctx.b.const_u32(1);
        let lsb = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, rebased, k13);
        let lsb = bin_u32(ctx, op::BITWISE_AND, lsb, one);
        let half = ctx.b.const_u32(0xFFF);
        let up = bin_u32(ctx, op::I_ADD, rebased, half);
        let up = bin_u32(ctx, op::I_ADD, up, lsb);
        bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, up, k13)
    };
    let inf = ctx.b.const_u32(0x7C00);
    let big = ctx.b.const_u32(if rtz { 0x7BFF } else { 0x7C00 });
    let over = cmp_u32(ctx, op::U_GREATER_THAN_EQUAL, normal, inf);
    let normal = sel_u32(ctx, over, big, normal);
    let infinity = ctx.b.const_u32(0x7F80_0000);
    let is_inf = cmp_u32(ctx, op::I_EQUAL, a, infinity);
    let normal = sel_u32(ctx, is_inf, inf, normal);
    let k23 = ctx.b.const_u32(23);
    let e = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, a, k23);
    let k126 = ctx.b.const_u32(126);
    let s = bin_u32(ctx, op::I_SUB, k126, e);
    let far = cmp_u32(ctx, op::U_GREATER_THAN, s, k31);
    let s = sel_u32(ctx, far, k31, s);
    let frac = ctx.b.const_u32(0x7F_FFFF);
    let hidden = ctx.b.const_u32(0x80_0000);
    let zero = ctx.b.const_u32(0);
    let a_frac = bin_u32(ctx, op::BITWISE_AND, a, frac);
    let mant = bin_u32(ctx, op::BITWISE_OR, a_frac, hidden);
    let f32_den = cmp_u32(ctx, op::I_EQUAL, e, zero);
    let mant = sel_u32(ctx, f32_den, zero, mant);
    let q = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, mant, s);
    let den = if rtz {
        q
    } else {
        let one = ctx.b.const_u32(1);
        let s1 = bin_u32(ctx, op::I_SUB, s, one);
        let half_sh = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, mant, s1);
        let half = bin_u32(ctx, op::BITWISE_AND, half_sh, one);
        let below_sh = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, one, s1);
        let below = bin_u32(ctx, op::I_SUB, below_sh, one);
        let rest = bin_u32(ctx, op::BITWISE_AND, mant, below);
        let rest_nz = cmp_u32(ctx, op::I_NOT_EQUAL, rest, zero);
        let rest_u = sel_u32(ctx, rest_nz, one, zero);
        let lsb = bin_u32(ctx, op::BITWISE_AND, q, one);
        let tie = bin_u32(ctx, op::BITWISE_OR, rest_u, lsb);
        let up = bin_u32(ctx, op::BITWISE_AND, half, tie);
        bin_u32(ctx, op::I_ADD, q, up)
    };
    let min_normal = ctx.b.const_u32(0x3880_0000);
    let small = cmp_u32(ctx, op::U_LESS_THAN, a, min_normal);
    let r = sel_u32(ctx, small, den, normal);
    let is_nan = cmp_u32(ctx, op::U_GREATER_THAN, a, infinity);
    let payload = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, a, k13);
    let low10 = ctx.b.const_u32(0x3FF);
    let quiet = ctx.b.const_u32(0x7E00);
    let payload_lo = bin_u32(ctx, op::BITWISE_AND, payload, low10);
    let nan = bin_u32(ctx, op::BITWISE_OR, payload_lo, quiet);
    let r = sel_u32(ctx, is_nan, nan, r);
    bin_u32(ctx, op::BITWISE_OR, r, sign)
}

pub(super) fn cvt_norm16_bits(
    ctx: &mut LowerCtx<'_>,
    mut h: SpvId,
    abs: bool,
    neg_mod: bool,
    signed: bool,
) -> SpvId {
    if abs {
        let m = ctx.b.const_u32(0x7FFF);
        h = bin_u32(ctx, op::BITWISE_AND, h, m);
    }
    if neg_mod {
        let m = ctx.b.const_u32(0x8000);
        h = bin_u32(ctx, op::BITWISE_XOR, h, m);
    }
    let scale = if signed { 0x7FFF } else { 0xFFFF };
    let k0 = ctx.b.const_u32(0);
    let k1 = ctx.b.const_u32(1);
    let k10 = ctx.b.const_u32(10);
    let mag_mask = ctx.b.const_u32(0x7FFF);
    let mag = bin_u32(ctx, op::BITWISE_AND, h, mag_mask);
    let k15 = ctx.b.const_u32(15);
    let neg_bit = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, h, k15);
    let neg = cmp_u32(ctx, op::I_NOT_EQUAL, neg_bit, k0);
    let exp = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, mag, k10);
    let k3ff = ctx.b.const_u32(0x3FF);
    let k400 = ctx.b.const_u32(0x400);
    let man = bin_u32(ctx, op::BITWISE_AND, mag, k3ff);
    let normal = bin_u32(ctx, op::BITWISE_OR, man, k400);
    let sub = cmp_u32(ctx, op::I_EQUAL, exp, k0);
    let m = sel_u32(ctx, sub, man, normal);
    let k25 = ctx.b.const_u32(25);
    let k24 = ctx.b.const_u32(24);
    let s_norm = bin_u32(ctx, op::I_SUB, k25, exp);
    let sh = sel_u32(ctx, sub, k24, s_norm);
    let ks = ctx.b.const_u32(scale);
    let p = bin_u32(ctx, op::I_MUL, m, ks);
    let q = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, p, sh);
    let one_s = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, k1, sh);
    let low_mask = bin_u32(ctx, op::I_SUB, one_s, k1);
    let rem = bin_u32(ctx, op::BITWISE_AND, p, low_mask);
    let half = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, one_s, k1);
    let above = cmp_u32(ctx, op::U_GREATER_THAN, rem, half);
    let tie = cmp_u32(ctx, op::I_EQUAL, rem, half);
    let q_lsb = bin_u32(ctx, op::BITWISE_AND, q, k1);
    let odd = cmp_u32(ctx, op::I_NOT_EQUAL, q_lsb, k0);
    let tie_up = bin_bool(ctx, op::LOGICAL_AND, tie, odd);
    let up = bin_bool(ctx, op::LOGICAL_OR, above, tie_up);
    let inc = sel_u32(ctx, up, k1, k0);
    let r = bin_u32(ctx, op::I_ADD, q, inc);
    let k_one_h = ctx.b.const_u32(0x3C00);
    let big = cmp_u32(ctx, op::U_GREATER_THAN_EQUAL, mag, k_one_h);
    let r = sel_u32(ctx, big, ks, r);
    let k_inf_h = ctx.b.const_u32(0x7C00);
    let nan = cmp_u32(ctx, op::U_GREATER_THAN, mag, k_inf_h);
    let r = sel_u32(ctx, nan, k0, r);
    let r = if signed {
        let n = bin_u32(ctx, op::I_SUB, k0, r);
        sel_u32(ctx, neg, n, r)
    } else {
        sel_u32(ctx, neg, k0, r)
    };
    let m16 = ctx.b.const_u32(0xFFFF);
    bin_u32(ctx, op::BITWISE_AND, r, m16)
}

pub(super) fn cvt_norm16_f32(ctx: &mut LowerCtx<'_>, a: SpvId, signed: bool) -> SpvId {
    let (lo, scale) = if signed {
        (-1.0f32, 32767.0f32)
    } else {
        (0.0f32, 65535.0f32)
    };
    let lo_c = ctx.b.const_f32(lo.to_bits());
    let hi_c = ctx.b.const_f32(1.0f32.to_bits());
    let clamped = glsl_f32(ctx, glsl_op::N_CLAMP, &[a, lo_c, hi_c]);
    let sc = ctx.b.const_f32(scale.to_bits());
    let scaled = bin_f32(ctx, op::F_MUL, clamped, sc);
    let rounded = glsl_f32(ctx, glsl_op::ROUND_EVEN, &[scaled]);
    let u32_ty = ctx.b.ty_u32();
    let r = ctx
        .b
        .emit_res(ctx.cur, op::CONVERT_F_TO_S, u32_ty, &[rounded]);
    let nan = is_nan_f32(ctx, a);
    let z = ctx.b.const_u32(0);
    let r = sel_u32(ctx, nan, z, r);
    let m16 = ctx.b.const_u32(0xFFFF);
    bin_u32(ctx, op::BITWISE_AND, r, m16)
}

pub(super) fn clamp_to_16(ctx: &mut LowerCtx<'_>, a: SpvId, signed: bool) -> SpvId {
    let clamped = if signed {
        let lo = ctx.b.const_u32((-32768i32) as u32);
        let hi = ctx.b.const_u32(32767);
        glsl_u32(ctx, glsl_op::S_CLAMP, &[a, lo, hi])
    } else {
        let hi = ctx.b.const_u32(0xFFFF);
        glsl_u32(ctx, glsl_op::U_MIN, &[a, hi])
    };
    let m16 = ctx.b.const_u32(0xFFFF);
    bin_u32(ctx, op::BITWISE_AND, clamped, m16)
}

pub(super) fn f32_to_i32_sat(ctx: &mut LowerCtx<'_>, a: SpvId) -> SpvId {
    let lo_f = ctx.b.const_f32((-2147483648.0f32).to_bits());
    let hi_f = ctx.b.const_f32(2147483648.0f32.to_bits());
    let zero_f = ctx.b.const_f32(0);
    let ge_hi = cmp_f32(ctx, op::F_ORD_GREATER_THAN_EQUAL, a, hi_f);
    let le_lo = cmp_f32(ctx, op::F_ORD_LESS_THAN_EQUAL, a, lo_f);
    let in_lo = cmp_f32(ctx, op::F_ORD_GREATER_THAN, a, lo_f);
    let in_hi = cmp_f32(ctx, op::F_ORD_LESS_THAN, a, hi_f);
    let in_range = bin_bool(ctx, op::LOGICAL_AND, in_lo, in_hi);
    let safe = sel_f32(ctx, in_range, a, zero_f);
    let u32_ty = ctx.b.ty_u32();
    let cv = ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_S, u32_ty, &[safe]);
    let z = ctx.b.const_u32(0);
    let max_i = ctx.b.const_u32(i32::MAX as u32);
    let min_i = ctx.b.const_u32(i32::MIN as u32);
    let r = sel_u32(ctx, in_range, cv, z);
    let r = sel_u32(ctx, le_lo, min_i, r);
    sel_u32(ctx, ge_hi, max_i, r)
}

pub(super) fn f32_to_u32_sat(ctx: &mut LowerCtx<'_>, a: SpvId) -> SpvId {
    let zero_f = ctx.b.const_f32(0);
    let hi_f = ctx.b.const_f32(4294967296.0f32.to_bits());
    let ge_hi = cmp_f32(ctx, op::F_ORD_GREATER_THAN_EQUAL, a, hi_f);
    let gt_z = cmp_f32(ctx, op::F_ORD_GREATER_THAN, a, zero_f);
    let lt_hi = cmp_f32(ctx, op::F_ORD_LESS_THAN, a, hi_f);
    let in_range = bin_bool(ctx, op::LOGICAL_AND, gt_z, lt_hi);
    let safe = sel_f32(ctx, in_range, a, zero_f);
    let u32_ty = ctx.b.ty_u32();
    let cv = ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_U, u32_ty, &[safe]);
    let z = ctx.b.const_u32(0);
    let max_u = ctx.b.const_u32(u32::MAX);
    let r = sel_u32(ctx, in_range, cv, z);
    sel_u32(ctx, ge_hi, max_u, r)
}

pub(super) fn f64_to_i32_sat(ctx: &mut LowerCtx<'_>, a: SpvId) -> SpvId {
    let bool_ty = ctx.b.ty_bool();
    let f64_ty = ctx.b.ty_f64();
    let lo_f = ctx.b.const_f64((-2147483648.0f64).to_bits());
    let hi_f = ctx.b.const_f64(2147483647.0f64.to_bits());
    let zero_f = ctx.b.const_f64(0);
    let ge_hi = ctx
        .b
        .emit_res(ctx.cur, op::F_ORD_GREATER_THAN_EQUAL, bool_ty, &[a, hi_f]);
    let le_lo = ctx
        .b
        .emit_res(ctx.cur, op::F_ORD_LESS_THAN_EQUAL, bool_ty, &[a, lo_f]);
    let in_lo = ctx
        .b
        .emit_res(ctx.cur, op::F_ORD_GREATER_THAN, bool_ty, &[a, lo_f]);
    let in_hi = ctx
        .b
        .emit_res(ctx.cur, op::F_ORD_LESS_THAN, bool_ty, &[a, hi_f]);
    let in_range = bin_bool(ctx, op::LOGICAL_AND, in_lo, in_hi);
    let safe = ctx
        .b
        .emit_res(ctx.cur, op::SELECT, f64_ty, &[in_range, a, zero_f]);
    let u32_ty = ctx.b.ty_u32();
    let cv = ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_S, u32_ty, &[safe]);
    let z = ctx.b.const_u32(0);
    let max_i = ctx.b.const_u32(i32::MAX as u32);
    let min_i = ctx.b.const_u32(i32::MIN as u32);
    let r = sel_u32(ctx, in_range, cv, z);
    let r = sel_u32(ctx, le_lo, min_i, r);
    sel_u32(ctx, ge_hi, max_i, r)
}

pub(super) fn f64_to_u32_sat(ctx: &mut LowerCtx<'_>, a: SpvId) -> SpvId {
    let bool_ty = ctx.b.ty_bool();
    let f64_ty = ctx.b.ty_f64();
    let zero_f = ctx.b.const_f64(0);
    let hi_f = ctx.b.const_f64(4294967295.0f64.to_bits());
    let ge_hi = ctx
        .b
        .emit_res(ctx.cur, op::F_ORD_GREATER_THAN_EQUAL, bool_ty, &[a, hi_f]);
    let gt_z = ctx
        .b
        .emit_res(ctx.cur, op::F_ORD_GREATER_THAN, bool_ty, &[a, zero_f]);
    let lt_hi = ctx
        .b
        .emit_res(ctx.cur, op::F_ORD_LESS_THAN, bool_ty, &[a, hi_f]);
    let in_range = bin_bool(ctx, op::LOGICAL_AND, gt_z, lt_hi);
    let safe = ctx
        .b
        .emit_res(ctx.cur, op::SELECT, f64_ty, &[in_range, a, zero_f]);
    let u32_ty = ctx.b.ty_u32();
    let cv = ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_U, u32_ty, &[safe]);
    let z = ctx.b.const_u32(0);
    let max_u = ctx.b.const_u32(u32::MAX);
    let r = sel_u32(ctx, in_range, cv, z);
    sel_u32(ctx, ge_hi, max_u, r)
}

// Pure u32 binary64 -> binary32 RNE conversion so shaders with only v_cvt_f32_f64 avoid Float64.
pub(super) fn f64_to_f32_bits(ctx: &mut LowerCtx<'_>, lo: SpvId, hi: SpvId) -> SpvId {
    let k0 = ctx.b.const_u32(0);
    let k1 = ctx.b.const_u32(1);
    let ksign = ctx.b.const_u32(0x8000_0000);
    let sign = bin_u32(ctx, op::BITWISE_AND, hi, ksign);
    let k20 = ctx.b.const_u32(20);
    let k7ff = ctx.b.const_u32(0x7FF);
    let exp64_sh = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, hi, k20);
    let exp64 = bin_u32(ctx, op::BITWISE_AND, exp64_sh, k7ff);
    let kfrac = ctx.b.const_u32(0x000F_FFFF);
    let frac_hi = bin_u32(ctx, op::BITWISE_AND, hi, kfrac);
    let frac_any = bin_u32(ctx, op::BITWISE_OR, frac_hi, lo);
    let frac_nz = cmp_u32(ctx, op::I_NOT_EQUAL, frac_any, k0);
    let k3 = ctx.b.const_u32(3);
    let k29 = ctx.b.const_u32(29);
    let m23_hi = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, frac_hi, k3);
    let m23_lo = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, lo, k29);
    let m23 = bin_u32(ctx, op::BITWISE_OR, m23_hi, m23_lo);
    let krem = ctx.b.const_u32(0x1FFF_FFFF);
    let rem = bin_u32(ctx, op::BITWISE_AND, lo, krem);
    let half_rem = ctx.b.const_u32(0x1000_0000);
    let gt_half = cmp_u32(ctx, op::U_GREATER_THAN, rem, half_rem);
    let eq_half = cmp_u32(ctx, op::I_EQUAL, rem, half_rem);
    let m23_lsb = bin_u32(ctx, op::BITWISE_AND, m23, k1);
    let m23_odd = cmp_u32(ctx, op::I_NOT_EQUAL, m23_lsb, k0);
    let tie_up = bin_bool(ctx, op::LOGICAL_AND, eq_half, m23_odd);
    let norm_round = bin_bool(ctx, op::LOGICAL_OR, gt_half, tie_up);
    let norm_inc = sel_u32(ctx, norm_round, k1, k0);
    let k896 = ctx.b.const_u32(896);
    let exp32 = bin_u32(ctx, op::I_SUB, exp64, k896);
    let k23 = ctx.b.const_u32(23);
    let exp32_sh = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, exp32, k23);
    let norm_sum = bin_u32(ctx, op::I_ADD, exp32_sh, m23);
    let norm_body = bin_u32(ctx, op::I_ADD, norm_sum, norm_inc);
    let norm_res = bin_u32(ctx, op::BITWISE_OR, sign, norm_body);

    let k897 = ctx.b.const_u32(897);
    let k32 = ctx.b.const_u32(32);
    let k31 = ctx.b.const_u32(31);
    let kimp = ctx.b.const_u32(0x0080_0000);
    let sig24 = bin_u32(ctx, op::BITWISE_OR, kimp, m23);
    let raw_shift = bin_u32(ctx, op::I_SUB, k897, exp64);
    let lt1 = cmp_u32(ctx, op::U_LESS_THAN, raw_shift, k1);
    let shift = sel_u32(ctx, lt1, k1, raw_shift);
    let gt23 = cmp_u32(ctx, op::U_GREATER_THAN, shift, k23);
    let shift = sel_u32(ctx, gt23, k23, shift);
    let sub_m = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, sig24, shift);
    let inv_shift = bin_u32(ctx, op::I_SUB, k32, shift);
    let lost = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, sig24, inv_shift);
    let round_bit = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, lost, k31);
    let round_on = cmp_u32(ctx, op::I_NOT_EQUAL, round_bit, k0);
    let klow31 = ctx.b.const_u32(0x7FFF_FFFF);
    let lost_lo = bin_u32(ctx, op::BITWISE_AND, lost, klow31);
    let sticky = bin_u32(ctx, op::BITWISE_OR, lost_lo, rem);
    let sticky_on = cmp_u32(ctx, op::I_NOT_EQUAL, sticky, k0);
    let sub_lsb = bin_u32(ctx, op::BITWISE_AND, sub_m, k1);
    let sub_odd = cmp_u32(ctx, op::I_NOT_EQUAL, sub_lsb, k0);
    let sub_tie = bin_bool(ctx, op::LOGICAL_OR, sticky_on, sub_odd);
    let sub_round = bin_bool(ctx, op::LOGICAL_AND, round_on, sub_tie);
    let sub_inc = sel_u32(ctx, sub_round, k1, k0);
    let sub_body = bin_u32(ctx, op::I_ADD, sub_m, sub_inc);
    let sub_res = bin_u32(ctx, op::BITWISE_OR, sign, sub_body);

    let k873 = ctx.b.const_u32(873);
    let eq873 = cmp_u32(ctx, op::I_EQUAL, exp64, k873);
    let round_min = bin_bool(ctx, op::LOGICAL_AND, eq873, frac_nz);
    let min_bit = sel_u32(ctx, round_min, k1, k0);
    let under_res = bin_u32(ctx, op::BITWISE_OR, sign, min_bit);

    let is_exp_all = cmp_u32(ctx, op::I_EQUAL, exp64, k7ff);
    let is_nan = bin_bool(ctx, op::LOGICAL_AND, is_exp_all, frac_nz);
    let inf_bits = ctx.b.const_u32(0x7F80_0000);
    let kqnan = ctx.b.const_u32(0x7FC0_0000);
    let nan_body = bin_u32(ctx, op::BITWISE_OR, kqnan, m23);
    let over_body = sel_u32(ctx, is_nan, nan_body, inf_bits);
    let over_res = bin_u32(ctx, op::BITWISE_OR, sign, over_body);

    let k874 = ctx.b.const_u32(874);
    let k1151 = ctx.b.const_u32(1151);
    let is_under = cmp_u32(ctx, op::U_LESS_THAN, exp64, k874);
    let is_sub = cmp_u32(ctx, op::U_LESS_THAN, exp64, k897);
    let is_over = cmp_u32(ctx, op::U_GREATER_THAN_EQUAL, exp64, k1151);
    let r = sel_u32(ctx, is_over, over_res, norm_res);
    let r = sel_u32(ctx, is_sub, sub_res, r);
    sel_u32(ctx, is_under, under_res, r)
}

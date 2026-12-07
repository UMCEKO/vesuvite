use super::*;

pub(super) fn lower_compare(ctx: &mut LowerCtx<'_>, inst: &Inst, rest: &str) -> Result<(), &'static str> {
    let (cmp_op, ty) = rest.rsplit_once('_').ok_or("a compare")?;
    let r = match ty {
        "f32" | "f16" if cmp_op == "class" => {
            let f16 = ty == "f16";
            let x = if f16 {
                let Fields::Valu(v) = &inst.fields else {
                    unreachable!()
                };
                let mut h = half_src(ctx, inst, 0)?;
                if v.abs & 1 != 0 {
                    let m = ctx.b.const_u32(0x7FFF);
                    h = bin_u32(ctx, op::BITWISE_AND, h, m);
                }
                if v.neg & 1 != 0 {
                    let s = ctx.b.const_u32(0x8000);
                    h = bin_u32(ctx, op::BITWISE_XOR, h, s);
                }
                h
            } else {
                let x = fsrc(ctx, inst, 0)?;
                ctx.as_u32(x)
            };
            let mask = src(ctx, inst, 1)?;
            let (exp_sh, sign_sh, exp_mask, mant_mask, quiet_bit) = if f16 {
                (10, 15, 0x1F, 0x03FF, 0x0200)
            } else {
                (23, 31, 0xFF, 0x7F_FFFF, 0x40_0000)
            };
            let k_exp = ctx.b.const_u32(exp_sh);
            let k_sign = ctx.b.const_u32(sign_sh);
            let k_emax = ctx.b.const_u32(exp_mask);
            let k_mant = ctx.b.const_u32(mant_mask);
            let k_quiet = ctx.b.const_u32(quiet_bit);
            let e = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, x, k_exp);
            let e = bin_u32(ctx, op::BITWISE_AND, e, k_emax);
            let m = bin_u32(ctx, op::BITWISE_AND, x, k_mant);
            let neg = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, x, k_sign);
            let zero = ctx.b.const_u32(0);
            let e0 = cmp_u32(ctx, op::I_EQUAL, e, zero);
            let emax = cmp_u32(ctx, op::I_EQUAL, e, k_emax);
            let m0 = cmp_u32(ctx, op::I_EQUAL, m, zero);
            let q = bin_u32(ctx, op::BITWISE_AND, x, k_quiet);
            let q = cmp_u32(ctx, op::I_NOT_EQUAL, q, zero);
            let normal = ctx.b.const_u32(8);
            let inf = ctx.b.const_u32(9);
            let zero_c = ctx.b.const_u32(6);
            let denorm = ctx.b.const_u32(7);
            let t = sel_u32(ctx, m0, zero_c, denorm);
            let t = sel_u32(ctx, e0, t, normal);
            let t = sel_u32(ctx, emax, inf, t);
            let eleven = ctx.b.const_u32(11);
            let mirrored = bin_u32(ctx, op::I_SUB, eleven, t);
            let is_neg = cmp_u32(ctx, op::I_NOT_EQUAL, neg, zero);
            let t = sel_u32(ctx, is_neg, mirrored, t);
            let one = ctx.b.const_u32(1);
            let nan_class = sel_u32(ctx, q, one, zero);
            let m_nz = not_bool(ctx, m0);
            let nan = bin_bool(ctx, op::LOGICAL_AND, m_nz, emax);
            let t = sel_u32(ctx, nan, nan_class, t);
            let bit = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, mask, t);
            let bit = bin_u32(ctx, op::BITWISE_AND, bit, one);
            cmp_u32(ctx, op::I_NOT_EQUAL, bit, zero)
        }
        "f64" if cmp_op == "class" => {
            let (lo, hi) = f64_pair(ctx, inst, 0)?;
            let mask = src(ctx, inst, 1)?;
            let k20 = ctx.b.const_u32(20);
            let k31 = ctx.b.const_u32(31);
            let k7ff = ctx.b.const_u32(0x7FF);
            let kmant = ctx.b.const_u32(0x000F_FFFF);
            let kquiet = ctx.b.const_u32(0x0008_0000);
            let zero = ctx.b.const_u32(0);
            let e_sh = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, hi, k20);
            let e = bin_u32(ctx, op::BITWISE_AND, e_sh, k7ff);
            let m_hi = bin_u32(ctx, op::BITWISE_AND, hi, kmant);
            let m_any = bin_u32(ctx, op::BITWISE_OR, m_hi, lo);
            let neg = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, hi, k31);
            let e0 = cmp_u32(ctx, op::I_EQUAL, e, zero);
            let emax = cmp_u32(ctx, op::I_EQUAL, e, k7ff);
            let m0 = cmp_u32(ctx, op::I_EQUAL, m_any, zero);
            let q_bit = bin_u32(ctx, op::BITWISE_AND, hi, kquiet);
            let q = cmp_u32(ctx, op::I_NOT_EQUAL, q_bit, zero);
            let normal = ctx.b.const_u32(8);
            let inf = ctx.b.const_u32(9);
            let zero_c = ctx.b.const_u32(6);
            let denorm = ctx.b.const_u32(7);
            let t = sel_u32(ctx, m0, zero_c, denorm);
            let t = sel_u32(ctx, e0, t, normal);
            let t = sel_u32(ctx, emax, inf, t);
            let eleven = ctx.b.const_u32(11);
            let mirrored = bin_u32(ctx, op::I_SUB, eleven, t);
            let is_neg = cmp_u32(ctx, op::I_NOT_EQUAL, neg, zero);
            let t = sel_u32(ctx, is_neg, mirrored, t);
            let one = ctx.b.const_u32(1);
            let nan_class = sel_u32(ctx, q, one, zero);
            let not_m0 = not_bool(ctx, m0);
            let nan = bin_bool(ctx, op::LOGICAL_AND, not_m0, emax);
            let t = sel_u32(ctx, nan, nan_class, t);
            let bit = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, mask, t);
            let bit = bin_u32(ctx, op::BITWISE_AND, bit, one);
            cmp_u32(ctx, op::I_NOT_EQUAL, bit, zero)
        }
        "f32" | "f16" => {
            if cmp_op == "f" || cmp_op == "tru" {
                let b = ctx.b.const_bool(cmp_op == "tru");
                lane_bits_for(ctx, inst, b);
                return Ok(());
            }
            let (a, b) = if ty == "f16" {
                (half_fsrc(ctx, inst, 0)?, half_fsrc(ctx, inst, 1)?)
            } else {
                (fsrc(ctx, inst, 0)?, fsrc(ctx, inst, 1)?)
            };
            compare_float(ctx, cmp_op, a, b, false)?
        }
        "f64" => {
            if cmp_op == "f" || cmp_op == "tru" {
                let b = ctx.b.const_bool(cmp_op == "tru");
                lane_bits_for(ctx, inst, b);
                return Ok(());
            }
            ctx.b.require_cap(cap::FLOAT64);
            let a = f64_src(ctx, inst, 0)?;
            let b = f64_src(ctx, inst, 1)?;
            compare_float(ctx, cmp_op, a, b, true)?
        }
        "u64" | "i64" => {
            if cmp_op == "f" || cmp_op == "t" {
                let b = ctx.b.const_bool(cmp_op == "t");
                lane_bits_for(ctx, inst, b);
                return Ok(());
            }
            let a = src64(ctx, inst, 0)?;
            let b = src64(ctx, inst, 1)?;
            let signed = ty == "i64";
            let opc = int_cmp_op(cmp_op, signed)?;
            let bool_ty = ctx.b.ty_bool();
            ctx.b.emit_res(ctx.cur, opc, bool_ty, &[a, b])
        }
        "u32" | "i32" | "u16" | "i16" => {
            if cmp_op == "f" || cmp_op == "t" {
                let b = ctx.b.const_bool(cmp_op == "t");
                lane_bits_for(ctx, inst, b);
                return Ok(());
            }
            let (a, b) = if ty.ends_with("16") {
                let mut a = half_src(ctx, inst, 0)?;
                let mut b = half_src(ctx, inst, 1)?;
                if ty == "i16" {
                    let k16 = ctx.b.const_u32(16);
                    for x in [&mut a, &mut b] {
                        let t = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, *x, k16);
                        *x = bin_u32(ctx, op::SHIFT_RIGHT_ARITHMETIC, t, k16);
                    }
                }
                (a, b)
            } else {
                (src(ctx, inst, 0)?, src(ctx, inst, 1)?)
            };
            let signed = ty == "i32" || ty == "i16";
            let opc = int_cmp_op(cmp_op, signed)?;
            cmp_u32(ctx, opc, a, b)
        }
        _ => return Err(inst.name()),
    };
    lane_bits_for(ctx, inst, r);
    Ok(())
}

pub(super) fn compare_float(
    ctx: &mut LowerCtx<'_>,
    cmp_op: &str,
    a: SpvId,
    b: SpvId,
    is_f64: bool,
) -> Result<SpvId, &'static str> {
    let bool_ty = ctx.b.ty_bool();
    match cmp_op {
        "o" => {
            let na = if is_f64 {
                ctx.b.emit_res(ctx.cur, op::IS_NAN, bool_ty, &[a])
            } else {
                is_nan_f32(ctx, a)
            };
            let nb = if is_f64 {
                ctx.b.emit_res(ctx.cur, op::IS_NAN, bool_ty, &[b])
            } else {
                is_nan_f32(ctx, b)
            };
            let any = bin_bool(ctx, op::LOGICAL_OR, na, nb);
            Ok(not_bool(ctx, any))
        }
        "u" => {
            let na = if is_f64 {
                ctx.b.emit_res(ctx.cur, op::IS_NAN, bool_ty, &[a])
            } else {
                is_nan_f32(ctx, a)
            };
            let nb = if is_f64 {
                ctx.b.emit_res(ctx.cur, op::IS_NAN, bool_ty, &[b])
            } else {
                is_nan_f32(ctx, b)
            };
            Ok(bin_bool(ctx, op::LOGICAL_OR, na, nb))
        }
        "lg" => {
            let lt = ctx
                .b
                .emit_res(ctx.cur, op::F_ORD_LESS_THAN, bool_ty, &[a, b]);
            let gt = ctx
                .b
                .emit_res(ctx.cur, op::F_ORD_GREATER_THAN, bool_ty, &[a, b]);
            Ok(bin_bool(ctx, op::LOGICAL_OR, lt, gt))
        }
        _ => {
            let opc = match cmp_op {
                "lt" => op::F_ORD_LESS_THAN,
                "eq" => op::F_ORD_EQUAL,
                "le" => op::F_ORD_LESS_THAN_EQUAL,
                "gt" => op::F_ORD_GREATER_THAN,
                "ge" => op::F_ORD_GREATER_THAN_EQUAL,
                "nge" => op::F_UNORD_LESS_THAN,
                "nlg" => op::F_UNORD_EQUAL,
                "ngt" => op::F_UNORD_LESS_THAN_EQUAL,
                "nle" => op::F_UNORD_GREATER_THAN,
                "neq" => op::F_UNORD_NOT_EQUAL,
                "nlt" => op::F_UNORD_GREATER_THAN_EQUAL,
                _ => return Err("a float compare"),
            };
            Ok(ctx.b.emit_res(ctx.cur, opc, bool_ty, &[a, b]))
        }
    }
}

pub(super) fn int_cmp_op(cmp_op: &str, signed: bool) -> Result<u16, &'static str> {
    Ok(match cmp_op {
        "eq" => op::I_EQUAL,
        "ne" | "lg" => op::I_NOT_EQUAL,
        "lt" if signed => op::S_LESS_THAN,
        "le" if signed => op::S_LESS_THAN_EQUAL,
        "gt" if signed => op::S_GREATER_THAN,
        "ge" if signed => op::S_GREATER_THAN_EQUAL,
        "lt" => op::U_LESS_THAN,
        "le" => op::U_LESS_THAN_EQUAL,
        "gt" => op::U_GREATER_THAN,
        "ge" => op::U_GREATER_THAN_EQUAL,
        _ => return Err("an integer compare"),
    })
}

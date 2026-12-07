use super::*;

pub(in crate::emit_spirv) fn lower_salu(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, &'static str> {
    let name = inst.name();
    if name == "s_setvskip" {
        return Ok(true);
    }
    let Fields::Sop { dst, src, imm } = &inst.fields else {
        return Ok(false);
    };
    let scc = inst.write(Reg::Scc);
    let dst_code = match dst {
        Some(Operand::Scalar { code, .. }) => Some(*code),
        _ => None,
    };
    let lo = dst_code.and_then(|c| inst.write(Reg::S(c)));
    if inst.write(Reg::S(EXEC)).is_some() || lo.is_some_and(|v| ctx.st.masks.contains_key(&v)) {
        return Ok(false);
    }
    if matches!(
        name,
        "s_setreg_imm32_b32"
            | "s_setreg_b32"
            | "s_getreg_b32"
            | "s_swappc_b64"
            | "s_setpc_b64"
            | "s_rfe_b64"
            | "s_call_b64"
            | "s_version"
            | "s_subvector_loop_begin"
            | "s_subvector_loop_end"
    ) || name.starts_with("s_waitcnt")
    {
        return Ok(false);
    }
    if name == "s_getpc_b64" {
        let at = ctx.b.const_u32(inst.machine.offset as u32 + 4);
        let z = ctx.b.const_u32(0);
        let hi = dst_code.and_then(|c| inst.write(Reg::S(c + 1)));
        set_opt(ctx, lo, SVal::U32(at));
        set_opt(ctx, hi, SVal::U32(z));
        return Ok(true);
    }
    if let Some(rest) = name.strip_prefix("s_bitcmp") {
        let bit = sop_src32(ctx, inst, name, dst, src, 1)?;
        let k31 = ctx.b.const_u32(31);
        let idx = bin_u32(ctx, op::BITWISE_AND, bit, k31);
        let word = if rest.ends_with("_b64") {
            let a = sop_half(ctx, inst, src, 0, 0)?;
            let b = sop_half(ctx, inst, src, 0, 1)?;
            let k32 = ctx.b.const_u32(32);
            let upper = bin_u32(ctx, op::BITWISE_AND, bit, k32);
            let z = ctx.b.const_u32(0);
            let is_hi = cmp_u32(ctx, op::I_NOT_EQUAL, upper, z);
            sel_u32(ctx, is_hi, b, a)
        } else {
            sop_src32(ctx, inst, name, dst, src, 0)?
        };
        let shifted = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, word, idx);
        let one = ctx.b.const_u32(1);
        let tested = bin_u32(ctx, op::BITWISE_AND, shifted, one);
        let want = ctx.b.const_u32(u32::from(rest.starts_with('1')));
        let r = cmp_u32(ctx, op::I_EQUAL, tested, want);
        set_opt(ctx, scc, SVal::Bool(r));
        return Ok(true);
    }
    if let Some(rest) = name.strip_prefix("s_cmp_").filter(|o| o.ends_with("_u64")) {
        let a0 = sop_half(ctx, inst, src, 0, 0)?;
        let b0 = sop_half(ctx, inst, src, 1, 0)?;
        let a1 = sop_half(ctx, inst, src, 0, 1)?;
        let b1 = sop_half(ctx, inst, src, 1, 1)?;
        let e0 = cmp_u32(ctx, op::I_EQUAL, a0, b0);
        let e1 = cmp_u32(ctx, op::I_EQUAL, a1, b1);
        let eq = bin_bool(ctx, op::LOGICAL_AND, e0, e1);
        let r = if rest.starts_with("lg") {
            not_bool(ctx, eq)
        } else {
            eq
        };
        set_opt(ctx, scc, SVal::Bool(r));
        return Ok(true);
    }
    if let Some(rest) = name.strip_prefix("s_cmp_").or(name.strip_prefix("s_cmpk_")) {
        let (a, b) = if name.starts_with("s_cmpk_") {
            let b = if rest.ends_with("_i32") {
                ctx.b.const_u32(i32::from(imm.unwrap_or(0) as i16) as u32)
            } else {
                ctx.b.const_u32(u32::from(imm.unwrap_or(0)))
            };
            (sop_src32(ctx, inst, name, dst, src, 0)?, b)
        } else {
            if rest.ends_with("64") {
                return Err("a 64-bit scalar compare");
            }
            (
                sop_src32(ctx, inst, name, dst, src, 0)?,
                sop_src32(ctx, inst, name, dst, src, 1)?,
            )
        };
        let signed = rest.ends_with("_i32");
        let p = match &rest[..2] {
            "eq" => op::I_EQUAL,
            "lg" => op::I_NOT_EQUAL,
            "gt" if signed => op::S_GREATER_THAN,
            "ge" if signed => op::S_GREATER_THAN_EQUAL,
            "lt" if signed => op::S_LESS_THAN,
            "le" if signed => op::S_LESS_THAN_EQUAL,
            "gt" => op::U_GREATER_THAN,
            "ge" => op::U_GREATER_THAN_EQUAL,
            "lt" => op::U_LESS_THAN,
            "le" => op::U_LESS_THAN_EQUAL,
            _ => return Err("a scalar compare"),
        };
        let r = cmp_u32(ctx, p, a, b);
        set_opt(ctx, scc, SVal::Bool(r));
        return Ok(true);
    }
    if name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64") {
        let hi = dst_code.and_then(|c| inst.write(Reg::S(c + 1)));
        return lower_salu_64(ctx, inst, name, dst, src, lo, hi, scc);
    }

    let sext16 = |c: &mut LowerCtx<'_>| c.b.const_u32(i32::from(imm.unwrap_or(0) as i16) as u32);
    let (r, carry): (SpvId, Option<SpvId>) = match name {
        "s_mov_b32" => (sop_src32(ctx, inst, name, dst, src, 0)?, None),
        "s_movk_i32" => (sext16(ctx), None),
        "s_cmov_b32" | "s_cmovk_i32" => {
            let cond = scc_in(ctx, inst)?;
            let old = operand(ctx, inst, dst.as_ref().ok_or("a missing operand")?)?;
            let new = if name == "s_cmovk_i32" {
                sext16(ctx)
            } else {
                sop_src32(ctx, inst, name, dst, src, 0)?
            };
            (sel_u32(ctx, cond, new, old), None)
        }
        "s_cselect_b32" => {
            let cond = scc_in(ctx, inst)?;
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let b = sop_src32(ctx, inst, name, dst, src, 1)?;
            (sel_u32(ctx, cond, a, b), None)
        }
        "s_sext_i32_i8" | "s_sext_i32_i16" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let sel = if name == "s_sext_i32_i8" { 0 } else { 4 };
            (select_bits(ctx, a, sel, true), None)
        }
        "s_brev_b32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let u32_ty = ctx.b.ty_u32();
            (ctx.b.emit_res(ctx.cur, op::BIT_REVERSE, u32_ty, &[a]), None)
        }
        "s_not_b32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let u32_ty = ctx.b.ty_u32();
            (ctx.b.emit_res(ctx.cur, op::NOT, u32_ty, &[a]), None)
        }
        "s_add_u32" | "s_add_i32" | "s_addk_i32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let b = if name == "s_addk_i32" {
                sext16(ctx)
            } else {
                sop_src32(ctx, inst, name, dst, src, 1)?
            };
            let r = bin_u32(ctx, op::I_ADD, a, b);
            let carry = if name == "s_add_u32" {
                Some(cmp_u32(ctx, op::U_LESS_THAN, r, a))
            } else {
                Some(signed_add_overflow(ctx, a, b, r))
            };
            (r, carry)
        }
        "s_sub_u32" | "s_sub_i32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let b = sop_src32(ctx, inst, name, dst, src, 1)?;
            let r = bin_u32(ctx, op::I_SUB, a, b);
            let carry = if name == "s_sub_u32" {
                Some(cmp_u32(ctx, op::U_LESS_THAN, a, b))
            } else {
                Some(signed_sub_overflow(ctx, a, b, r))
            };
            (r, carry)
        }
        "s_addc_u32" | "s_subb_u32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let b = sop_src32(ctx, inst, name, dst, src, 1)?;
            let cin = scc_in(ctx, inst)?;
            let (r, carry) = add_sub_carry(ctx, name == "s_addc_u32", a, b, Some(cin));
            (r, Some(carry))
        }
        "s_mul_i32" | "s_mulk_i32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let b = if name == "s_mulk_i32" {
                sext16(ctx)
            } else {
                sop_src32(ctx, inst, name, dst, src, 1)?
            };
            (bin_u32(ctx, op::I_MUL, a, b), None)
        }
        "s_mul_hi_u32" | "s_mul_hi_i32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let b = sop_src32(ctx, inst, name, dst, src, 1)?;
            (mul_hi(ctx, a, b, name == "s_mul_hi_i32"), None)
        }
        "s_flbit_i32_b32" | "s_flbit_i32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            (first_bit_hi(ctx, a, name == "s_flbit_i32"), None)
        }
        "s_bcnt0_i32_b32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let u32_ty = ctx.b.ty_u32();
            let ones = ctx.b.emit_res(ctx.cur, op::BIT_COUNT, u32_ty, &[a]);
            let w = ctx.b.const_u32(32);
            (bin_u32(ctx, op::I_SUB, w, ones), None)
        }
        "s_bcnt1_i32_b32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let u32_ty = ctx.b.ty_u32();
            (ctx.b.emit_res(ctx.cur, op::BIT_COUNT, u32_ty, &[a]), None)
        }
        "s_ff1_i32_b32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            (glsl_u32(ctx, glsl_op::FIND_I_LSB, &[a]), None)
        }
        "s_ff0_i32_b32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let u32_ty = ctx.b.ty_u32();
            let na = ctx.b.emit_res(ctx.cur, op::NOT, u32_ty, &[a]);
            (glsl_u32(ctx, glsl_op::FIND_I_LSB, &[na]), None)
        }
        "s_bfe_u32" | "s_bfe_i32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let b = sop_src32(ctx, inst, name, dst, src, 1)?;
            let k16 = ctx.b.const_u32(16);
            let k127 = ctx.b.const_u32(0x7F);
            let w = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, b, k16);
            let w = bin_u32(ctx, op::BITWISE_AND, w, k127);
            (bfe(ctx, a, b, w, name == "s_bfe_i32"), None)
        }
        "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32" | "s_nand_b32"
        | "s_nor_b32" | "s_xnor_b32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let mut b = sop_src32(ctx, inst, name, dst, src, 1)?;
            let u32_ty = ctx.b.ty_u32();
            if name.contains("n2") {
                b = ctx.b.emit_res(ctx.cur, op::NOT, u32_ty, &[b]);
            }
            let opc = match &name[2..5] {
                "and" | "nan" => op::BITWISE_AND,
                "or_" | "orn" | "nor" => op::BITWISE_OR,
                _ => op::BITWISE_XOR,
            };
            let mut r = bin_u32(ctx, opc, a, b);
            if matches!(name, "s_nand_b32" | "s_nor_b32" | "s_xnor_b32") {
                r = ctx.b.emit_res(ctx.cur, op::NOT, u32_ty, &[r]);
            }
            (r, None)
        }
        "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let b = sop_src32(ctx, inst, name, dst, src, 1)?;
            let k31 = ctx.b.const_u32(31);
            let sh = bin_u32(ctx, op::BITWISE_AND, b, k31);
            let opc = match name {
                "s_lshl_b32" => op::SHIFT_LEFT_LOGICAL,
                "s_lshr_b32" => op::SHIFT_RIGHT_LOGICAL,
                _ => op::SHIFT_RIGHT_ARITHMETIC,
            };
            (bin_u32(ctx, opc, a, sh), None)
        }
        "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let b = sop_src32(ctx, inst, name, dst, src, 1)?;
            let shift = u32::from(name.as_bytes()[6] - b'0');
            let k = ctx.b.const_u32(shift);
            let t = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, a, k);
            let r = bin_u32(ctx, op::I_ADD, t, b);
            let hi_sh = ctx.b.const_u32(32 - shift);
            let hi = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, a, hi_sh);
            let z = ctx.b.const_u32(0);
            let shift_ov = cmp_u32(ctx, op::I_NOT_EQUAL, hi, z);
            let add_ov = cmp_u32(ctx, op::U_LESS_THAN, r, t);
            let carry = bin_bool(ctx, op::LOGICAL_OR, shift_ov, add_ov);
            (r, Some(carry))
        }
        "s_min_u32" | "s_max_u32" | "s_min_i32" | "s_max_i32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let b = sop_src32(ctx, inst, name, dst, src, 1)?;
            let p = match name {
                "s_min_u32" => op::U_LESS_THAN,
                "s_max_u32" => op::U_GREATER_THAN,
                "s_min_i32" => op::S_LESS_THAN,
                _ => op::S_GREATER_THAN,
            };
            let t = cmp_u32(ctx, p, a, b);
            (sel_u32(ctx, t, a, b), Some(t))
        }
        "s_abs_i32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let z = ctx.b.const_u32(0);
            let neg = cmp_u32(ctx, op::S_LESS_THAN, a, z);
            let n = bin_u32(ctx, op::I_SUB, z, a);
            (sel_u32(ctx, neg, n, a), None)
        }
        "s_absdiff_i32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let b = sop_src32(ctx, inst, name, dst, src, 1)?;
            let d = bin_u32(ctx, op::I_SUB, a, b);
            let z = ctx.b.const_u32(0);
            let neg = cmp_u32(ctx, op::S_LESS_THAN, d, z);
            let n = bin_u32(ctx, op::I_SUB, z, d);
            (sel_u32(ctx, neg, n, d), None)
        }
        "s_bitset0_b32" | "s_bitset1_b32" => {
            let old = operand(ctx, inst, dst.as_ref().ok_or("a missing operand")?)?;
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let k31 = ctx.b.const_u32(31);
            let one = ctx.b.const_u32(1);
            let sh = bin_u32(ctx, op::BITWISE_AND, a, k31);
            let bit = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, one, sh);
            if name == "s_bitset1_b32" {
                (bin_u32(ctx, op::BITWISE_OR, old, bit), None)
            } else {
                let u32_ty = ctx.b.ty_u32();
                let nb = ctx.b.emit_res(ctx.cur, op::NOT, u32_ty, &[bit]);
                (bin_u32(ctx, op::BITWISE_AND, old, nb), None)
            }
        }
        "s_bfm_b32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let b = sop_src32(ctx, inst, name, dst, src, 1)?;
            let k31 = ctx.b.const_u32(31);
            let one = ctx.b.const_u32(1);
            let a = bin_u32(ctx, op::BITWISE_AND, a, k31);
            let b = bin_u32(ctx, op::BITWISE_AND, b, k31);
            let m = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, one, a);
            let m = bin_u32(ctx, op::I_SUB, m, one);
            (bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, m, b), None)
        }
        "s_pack_ll_b32_b16" | "s_pack_lh_b32_b16" | "s_pack_hh_b32_b16" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let b = sop_src32(ctx, inst, name, dst, src, 1)?;
            let k16 = ctx.b.const_u32(16);
            let m16 = ctx.b.const_u32(0xFFFF);
            let lo_src = if name == "s_pack_hh_b32_b16" {
                bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, a, k16)
            } else {
                a
            };
            let hi_src = if name == "s_pack_ll_b32_b16" {
                b
            } else {
                bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, b, k16)
            };
            let lo_half = bin_u32(ctx, op::BITWISE_AND, lo_src, m16);
            let hi_half = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, hi_src, k16);
            (bin_u32(ctx, op::BITWISE_OR, lo_half, hi_half), None)
        }
        _ => return Ok(false),
    };
    set_opt(ctx, lo, SVal::U32(r));
    if let Some(scc_v) = scc {
        if let Some(k) = carry {
            ctx.vals.insert(scc_v, SVal::Bool(k));
        } else if !matches!(
            name,
            "s_mov_b32"
                | "s_movk_i32"
                | "s_cmov_b32"
                | "s_cmovk_i32"
                | "s_cselect_b32"
                | "s_brev_b32"
                | "s_mul_i32"
                | "s_mulk_i32"
                | "s_mul_hi_u32"
                | "s_mul_hi_i32"
                | "s_sext_i32_i8"
                | "s_sext_i32_i16"
                | "s_bfm_b32"
                | "s_bitset0_b32"
                | "s_bitset1_b32"
                | "s_flbit_i32_b32"
                | "s_flbit_i32"
                | "s_ff0_i32_b32"
                | "s_ff1_i32_b32"
                | "s_pack_ll_b32_b16"
                | "s_pack_lh_b32_b16"
                | "s_pack_hh_b32_b16"
        ) {
            let z = ctx.b.const_u32(0);
            let nz = cmp_u32(ctx, op::I_NOT_EQUAL, r, z);
            ctx.vals.insert(scc_v, SVal::Bool(nz));
        }
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_salu_64(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    name: &'static str,
    dst: &Option<Operand>,
    src: &[Operand],
    lo: Option<crate::ir::Value>,
    hi: Option<crate::ir::Value>,
    scc: Option<crate::ir::Value>,
) -> Result<bool, &'static str> {
    let nonzero64 = |c: &mut LowerCtx<'_>, a: SpvId, b: SpvId| {
        let o = bin_u32(c, op::BITWISE_OR, a, b);
        let z = c.b.const_u32(0);
        cmp_u32(c, op::I_NOT_EQUAL, o, z)
    };
    match name {
        "s_bcnt0_i32_b64" | "s_bcnt1_i32_b64" => {
            let a = sop_half(ctx, inst, src, 0, 0)?;
            let b = sop_half(ctx, inst, src, 0, 1)?;
            let u32_ty = ctx.b.ty_u32();
            let na = ctx.b.emit_res(ctx.cur, op::BIT_COUNT, u32_ty, &[a]);
            let nb = ctx.b.emit_res(ctx.cur, op::BIT_COUNT, u32_ty, &[b]);
            let ones = bin_u32(ctx, op::I_ADD, na, nb);
            let r = if name == "s_bcnt0_i32_b64" {
                let w = ctx.b.const_u32(64);
                bin_u32(ctx, op::I_SUB, w, ones)
            } else {
                ones
            };
            set_opt(ctx, lo, SVal::U32(r));
            let z = ctx.b.const_u32(0);
            let s = cmp_u32(ctx, op::I_NOT_EQUAL, r, z);
            set_opt(ctx, scc, SVal::Bool(s));
        }
        "s_ff1_i32_b64" | "s_ff0_i32_b64" => {
            let mut a = sop_half(ctx, inst, src, 0, 0)?;
            let mut b = sop_half(ctx, inst, src, 0, 1)?;
            if name == "s_ff0_i32_b64" {
                let u32_ty = ctx.b.ty_u32();
                a = ctx.b.emit_res(ctx.cur, op::NOT, u32_ty, &[a]);
                b = ctx.b.emit_res(ctx.cur, op::NOT, u32_ty, &[b]);
            }
            let fa = glsl_u32(ctx, glsl_op::FIND_I_LSB, &[a]);
            let fb = glsl_u32(ctx, glsl_op::FIND_I_LSB, &[b]);
            let z = ctx.b.const_u32(0);
            let k32 = ctx.b.const_u32(32);
            let fb32 = bin_u32(ctx, op::I_ADD, fb, k32);
            let b_zero = cmp_u32(ctx, op::I_EQUAL, b, z);
            let fb = sel_u32(ctx, b_zero, fb, fb32);
            let a_nz = cmp_u32(ctx, op::I_NOT_EQUAL, a, z);
            let r = sel_u32(ctx, a_nz, fa, fb);
            set_opt(ctx, lo, SVal::U32(r));
        }
        "s_flbit_i32_b64" | "s_flbit_i32_i64" => {
            let a = sop_half(ctx, inst, src, 0, 0)?;
            let b = sop_half(ctx, inst, src, 0, 1)?;
            let r = first_bit_hi64(ctx, a, b, name == "s_flbit_i32_i64");
            set_opt(ctx, lo, SVal::U32(r));
        }
        "s_brev_b64" => {
            let a = sop_half(ctx, inst, src, 0, 0)?;
            let b = sop_half(ctx, inst, src, 0, 1)?;
            let u32_ty = ctx.b.ty_u32();
            let ra = ctx.b.emit_res(ctx.cur, op::BIT_REVERSE, u32_ty, &[a]);
            let rb = ctx.b.emit_res(ctx.cur, op::BIT_REVERSE, u32_ty, &[b]);
            set_opt(ctx, lo, SVal::U32(rb));
            set_opt(ctx, hi, SVal::U32(ra));
        }
        "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64" | "s_nand_b64"
        | "s_nor_b64" | "s_xnor_b64" | "s_not_b64" => {
            let u32_ty = ctx.b.ty_u32();
            let mut r = [0u32; 2];
            for h in 0..2u8 {
                let a = sop_half(ctx, inst, src, 0, h)?;
                r[usize::from(h)] = if name == "s_not_b64" {
                    ctx.b.emit_res(ctx.cur, op::NOT, u32_ty, &[a])
                } else {
                    let mut b = sop_half(ctx, inst, src, 1, h)?;
                    if name.contains("n2") {
                        b = ctx.b.emit_res(ctx.cur, op::NOT, u32_ty, &[b]);
                    }
                    let opc = match &name[2..5] {
                        "and" | "nan" => op::BITWISE_AND,
                        "or_" | "orn" | "nor" => op::BITWISE_OR,
                        _ => op::BITWISE_XOR,
                    };
                    let x = bin_u32(ctx, opc, a, b);
                    if matches!(name, "s_nand_b64" | "s_nor_b64" | "s_xnor_b64") {
                        ctx.b.emit_res(ctx.cur, op::NOT, u32_ty, &[x])
                    } else {
                        x
                    }
                };
            }
            set_opt(ctx, lo, SVal::U32(r[0]));
            set_opt(ctx, hi, SVal::U32(r[1]));
            let s = nonzero64(ctx, r[0], r[1]);
            set_opt(ctx, scc, SVal::Bool(s));
        }
        "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
            let a = sop_half(ctx, inst, src, 0, 0)?;
            let b = sop_half(ctx, inst, src, 0, 1)?;
            let n = sop_src32(ctx, inst, name, dst, src, 1)?;
            let x = join64(ctx, a, b);
            let k63 = ctx.b.const_u32(63);
            let n = bin_u32(ctx, op::BITWISE_AND, n, k63);
            let u64_ty = ctx.b.ty_u64();
            let n64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[n]);
            let opc = match name {
                "s_lshl_b64" => op::SHIFT_LEFT_LOGICAL,
                "s_lshr_b64" => op::SHIFT_RIGHT_LOGICAL,
                _ => op::SHIFT_RIGHT_ARITHMETIC,
            };
            let r = ctx.b.emit_res(ctx.cur, opc, u64_ty, &[x, n64]);
            let (rl, rh) = split64(ctx, r);
            set_opt(ctx, lo, SVal::U32(rl));
            set_opt(ctx, hi, SVal::U32(rh));
            let s = nonzero64(ctx, rl, rh);
            set_opt(ctx, scc, SVal::Bool(s));
        }
        "s_mov_b64" => {
            for (h, v) in [(0, lo), (1, hi)] {
                let val = match sop_half(ctx, inst, src, 0, h) {
                    Ok(a) => SVal::U32(a),
                    Err(why) => SVal::Missing(why),
                };
                set_opt(ctx, v, val);
            }
        }
        "s_cmov_b64" => {
            let cond = scc_in(ctx, inst)?;
            let Some(Operand::Scalar { code, .. }) = *dst else {
                return Err("a missing operand");
            };
            for (h, v) in [(0u8, lo), (1u8, hi)] {
                let old = ctx.u32_of(inst.read(Reg::S(code + h)).ok_or("an unread operand")?)?;
                let new = sop_half(ctx, inst, src, 0, h)?;
                let r = sel_u32(ctx, cond, new, old);
                set_opt(ctx, v, SVal::U32(r));
            }
        }
        "s_cselect_b64" => {
            let cond = scc_in(ctx, inst)?;
            for (h, v) in [(0, lo), (1, hi)] {
                let a = sop_half(ctx, inst, src, 0, h)?;
                let b = sop_half(ctx, inst, src, 1, h)?;
                let r = sel_u32(ctx, cond, a, b);
                set_opt(ctx, v, SVal::U32(r));
            }
        }
        "s_bitset0_b64" | "s_bitset1_b64" => {
            let Some(Operand::Scalar { code, .. }) = *dst else {
                return Err("a missing operand");
            };
            let o0 = ctx.u32_of(inst.read(Reg::S(code)).ok_or("an unread operand")?)?;
            let o1 = ctx.u32_of(inst.read(Reg::S(code + 1)).ok_or("an unread operand")?)?;
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let old64 = join64(ctx, o0, o1);
            let u64_ty = ctx.b.ty_u64();
            let k63 = ctx.b.const_u32(63);
            let sh = bin_u32(ctx, op::BITWISE_AND, a, k63);
            let sh64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[sh]);
            let one64 = ctx.b.const_u64(1);
            let bit = ctx
                .b
                .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u64_ty, &[one64, sh64]);
            let res = if name == "s_bitset1_b64" {
                ctx.b
                    .emit_res(ctx.cur, op::BITWISE_OR, u64_ty, &[old64, bit])
            } else {
                let nb = ctx.b.emit_res(ctx.cur, op::NOT, u64_ty, &[bit]);
                ctx.b
                    .emit_res(ctx.cur, op::BITWISE_AND, u64_ty, &[old64, nb])
            };
            let (rl, rh) = split64(ctx, res);
            set_opt(ctx, lo, SVal::U32(rl));
            set_opt(ctx, hi, SVal::U32(rh));
        }
        "s_bfm_b64" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let b = sop_src32(ctx, inst, name, dst, src, 1)?;
            let u64_ty = ctx.b.ty_u64();
            let k63 = ctx.b.const_u32(63);
            let a = bin_u32(ctx, op::BITWISE_AND, a, k63);
            let b = bin_u32(ctx, op::BITWISE_AND, b, k63);
            let a64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[a]);
            let b64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[b]);
            let one64 = ctx.b.const_u64(1);
            let m = ctx
                .b
                .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u64_ty, &[one64, a64]);
            let m = ctx.b.emit_res(ctx.cur, op::I_SUB, u64_ty, &[m, one64]);
            let r = ctx
                .b
                .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u64_ty, &[m, b64]);
            let (rl, rh) = split64(ctx, r);
            set_opt(ctx, lo, SVal::U32(rl));
            set_opt(ctx, hi, SVal::U32(rh));
        }
        "s_bfe_u64" | "s_bfe_i64" => {
            let a = sop_half(ctx, inst, src, 0, 0)?;
            let b = sop_half(ctx, inst, src, 0, 1)?;
            let x = join64(ctx, a, b);
            let ctrl = sop_src32(ctx, inst, name, dst, src, 1)?;
            let k16 = ctx.b.const_u32(16);
            let k127 = ctx.b.const_u32(0x7F);
            let w = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, ctrl, k16);
            let w = bin_u32(ctx, op::BITWISE_AND, w, k127);
            let r = bfe64(ctx, x, ctrl, w, name == "s_bfe_i64");
            let (rl, rh) = split64(ctx, r);
            set_opt(ctx, lo, SVal::U32(rl));
            set_opt(ctx, hi, SVal::U32(rh));
            let s = nonzero64(ctx, rl, rh);
            set_opt(ctx, scc, SVal::Bool(s));
        }
        "s_bitreplicate_b64_b32" => {
            let a = sop_src32(ctx, inst, name, dst, src, 0)?;
            let (rl, rh) = bitreplicate_32_to_64(ctx, a);
            set_opt(ctx, lo, SVal::U32(rl));
            set_opt(ctx, hi, SVal::U32(rh));
        }
        _ => return Ok(false),
    }
    Ok(true)
}

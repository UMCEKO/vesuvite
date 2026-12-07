use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Inst, M0, Reg, VCC};

use super::LowerCtx;
use super::types::{SVal, ScalarTy, SpvId, TypeKey, cap, dec, glsl_op, op};

pub(super) fn lower_salu(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, &'static str> {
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
fn lower_salu_64(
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

pub(super) fn lower_cvt_pack(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        return Ok(false);
    };
    let name = inst.name();
    let guard = ctx.guard(ctx.cur_ir, ctx.cur_inst);

    if let Some(op_name) = name.strip_prefix("v_pk_") {
        return lower_packed16(ctx, inst, op_name, guard).map(|()| true);
    }

    match name {
        "v_cvt_i32_f32" | "v_cvt_u32_f32" | "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32" => {
            let mut a = fsrc(ctx, inst, 0)?;
            if name == "v_cvt_rpi_i32_f32" {
                let h = ctx.b.const_f32(0.5f32.to_bits());
                a = bin_f32(ctx, op::F_ADD, a, h);
            }
            if matches!(name, "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32") {
                a = glsl_f32(ctx, glsl_op::FLOOR, &[a]);
            }
            let r = if name == "v_cvt_u32_f32" {
                f32_to_u32_sat(ctx, a)
            } else {
                f32_to_i32_sat(ctx, a)
            };
            write_i(ctx, inst, r, guard)?;
        }
        "v_cvt_f32_i32" | "v_cvt_f32_u32" | "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1"
        | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
            let mut a = src(ctx, inst, 0)?;
            if let Some(n) = name.strip_prefix("v_cvt_f32_ubyte") {
                let sh = ctx.b.const_u32(8 * u32::from(n.as_bytes()[0] - b'0'));
                let ff = ctx.b.const_u32(0xFF);
                a = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, a, sh);
                a = bin_u32(ctx, op::BITWISE_AND, a, ff);
            }
            let f32_ty = ctx.b.ty_f32();
            let opc = if name == "v_cvt_f32_i32" {
                op::CONVERT_S_TO_F
            } else {
                op::CONVERT_U_TO_F
            };
            let r = ctx.b.emit_res(ctx.cur, opc, f32_ty, &[a]);
            write_f(ctx, inst, r, guard)?;
        }
        "v_cvt_off_f32_i4" => {
            let a = src(ctx, inst, 0)?;
            let k28 = ctx.b.const_u32(28);
            let t = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, a, k28);
            let s = bin_u32(ctx, op::SHIFT_RIGHT_ARITHMETIC, t, k28);
            let f32_ty = ctx.b.ty_f32();
            let f = ctx.b.emit_res(ctx.cur, op::CONVERT_S_TO_F, f32_ty, &[s]);
            let scale = ctx.b.const_f32(0.0625f32.to_bits());
            let r = bin_f32(ctx, op::F_MUL, f, scale);
            write_f(ctx, inst, r, guard)?;
        }
        "v_cvt_f32_f16" => {
            let f = half_fsrc(ctx, inst, 0)?;
            write_f(ctx, inst, f, guard)?;
        }
        "v_cvt_f16_f32" => {
            let f = fsrc(ctx, inst, 0)?;
            let f = apply_f32_out_mods(ctx, v.omod, v.clamp, f);
            let h = f16_narrow(ctx, f);
            write_half(ctx, inst, h, guard)?;
        }
        "v_cvt_pkrtz_f16_f32" => {
            let a = fsrc(ctx, inst, 0)?;
            let b = fsrc(ctx, inst, 1)?;
            let lo = f16_bits(ctx, a, true);
            let hi = f16_bits(ctx, b, true);
            let k16 = ctx.b.const_u32(16);
            let hi = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, hi, k16);
            let r = bin_u32(ctx, op::BITWISE_OR, lo, hi);
            write_i(ctx, inst, r, guard)?;
        }
        "v_cvt_f16_u16" | "v_cvt_f16_i16" => {
            let mut x = half_src(ctx, inst, 0)?;
            let opc = if name == "v_cvt_f16_i16" {
                let k16 = ctx.b.const_u32(16);
                let t = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, x, k16);
                x = bin_u32(ctx, op::SHIFT_RIGHT_ARITHMETIC, t, k16);
                op::CONVERT_S_TO_F
            } else {
                op::CONVERT_U_TO_F
            };
            let f32_ty = ctx.b.ty_f32();
            let f = ctx.b.emit_res(ctx.cur, opc, f32_ty, &[x]);
            let f = apply_f32_out_mods(ctx, v.omod, v.clamp, f);
            let h = f16_narrow(ctx, f);
            write_half(ctx, inst, h, guard)?;
        }
        "v_cvt_u16_f16" | "v_cvt_i16_f16" => {
            if v.clamp || v.omod != 0 {
                return Err("modifiers on a 16-bit integer operation");
            }
            let a = half_fsrc(ctx, inst, 0)?;
            let (lo, hi) = if name == "v_cvt_u16_f16" {
                (0.0f32, 65535.0f32)
            } else {
                (-32768.0f32, 32767.0f32)
            };
            let lo_c = ctx.b.const_f32(lo.to_bits());
            let hi_c = ctx.b.const_f32(hi.to_bits());
            let t = glsl_f32(ctx, glsl_op::N_CLAMP, &[a, lo_c, hi_c]);
            let u32_ty = ctx.b.ty_u32();
            let r = ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_S, u32_ty, &[t]);
            let nan = is_nan_f32(ctx, a);
            let z = ctx.b.const_u32(0);
            let r = sel_u32(ctx, nan, z, r);
            write_half(ctx, inst, r, guard)?;
        }
        "v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16" => {
            if v.clamp || v.omod != 0 {
                return Err("modifiers on a 16-bit integer operation");
            }
            let h = half_src(ctx, inst, 0)?;
            let r = cvt_norm16_bits(
                ctx,
                h,
                v.abs & 1 != 0,
                v.neg & 1 != 0,
                name == "v_cvt_norm_i16_f16",
            );
            write_half(ctx, inst, r, guard)?;
        }
        "v_cvt_pknorm_i16_f16" | "v_cvt_pknorm_u16_f16" => {
            let signed = name == "v_cvt_pknorm_i16_f16";
            let h0 = half_src(ctx, inst, 0)?;
            let h1 = half_src(ctx, inst, 1)?;
            let lo = cvt_norm16_bits(ctx, h0, v.abs & 1 != 0, v.neg & 1 != 0, signed);
            let hi = cvt_norm16_bits(ctx, h1, v.abs & 2 != 0, v.neg & 2 != 0, signed);
            let k16 = ctx.b.const_u32(16);
            let hi = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, hi, k16);
            let r = bin_u32(ctx, op::BITWISE_OR, lo, hi);
            write_i(ctx, inst, r, guard)?;
        }
        "v_cvt_pknorm_i16_f32" | "v_cvt_pknorm_u16_f32" => {
            let signed = name == "v_cvt_pknorm_i16_f32";
            let a = fsrc(ctx, inst, 0)?;
            let b = fsrc(ctx, inst, 1)?;
            let lo = cvt_norm16_f32(ctx, a, signed);
            let hi = cvt_norm16_f32(ctx, b, signed);
            let k16 = ctx.b.const_u32(16);
            let hi = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, hi, k16);
            let r = bin_u32(ctx, op::BITWISE_OR, lo, hi);
            write_i(ctx, inst, r, guard)?;
        }
        "v_cvt_pk_u16_u32" | "v_cvt_pk_i16_i32" => {
            let signed = name == "v_cvt_pk_i16_i32";
            let a = src(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let lo = clamp_to_16(ctx, a, signed);
            let hi = clamp_to_16(ctx, b, signed);
            let k16 = ctx.b.const_u32(16);
            let hi = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, hi, k16);
            let r = bin_u32(ctx, op::BITWISE_OR, lo, hi);
            write_i(ctx, inst, r, guard)?;
        }
        "v_cvt_pk_u8_f32" => {
            let f = fsrc(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let d = src(ctx, inst, 2)?;
            let f = glsl_f32(ctx, glsl_op::ROUND_EVEN, &[f]);
            let zero_f = ctx.b.const_f32(0);
            let max_f = ctx.b.const_f32(255.0f32.to_bits());
            let f = glsl_f32(ctx, glsl_op::N_CLAMP, &[f, zero_f, max_f]);
            let u32_ty = ctx.b.ty_u32();
            let x = ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_U, u32_ty, &[f]);
            let k3 = ctx.b.const_u32(3);
            let sh = bin_u32(ctx, op::BITWISE_AND, b, k3);
            let sh = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, sh, k3);
            let x = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, x, sh);
            let ff = ctx.b.const_u32(0xFF);
            let hole = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, ff, sh);
            let hole = ctx.b.emit_res(ctx.cur, op::NOT, u32_ty, &[hole]);
            let d = bin_u32(ctx, op::BITWISE_AND, d, hole);
            let r = bin_u32(ctx, op::BITWISE_OR, d, x);
            write_i(ctx, inst, r, guard)?;
        }
        "v_pack_b32_f16" => {
            let mut halves = [0u32; 2];
            for k in 0..2 {
                let oper = v.src.get(k).ok_or("a missing operand")?;
                let mut x = f16_operand(ctx, inst, oper)?;
                if v.opsel >> k & 1 != 0 {
                    let k16 = ctx.b.const_u32(16);
                    x = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, x, k16);
                }
                let mask = ctx
                    .b
                    .const_u32(if v.abs >> k & 1 != 0 { 0x7FFF } else { 0xFFFF });
                x = bin_u32(ctx, op::BITWISE_AND, x, mask);
                if v.neg >> k & 1 != 0 {
                    let sign = ctx.b.const_u32(0x8000);
                    x = bin_u32(ctx, op::BITWISE_XOR, x, sign);
                }
                halves[k] = x;
            }
            let k16 = ctx.b.const_u32(16);
            let hi = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, halves[1], k16);
            let r = bin_u32(ctx, op::BITWISE_OR, halves[0], hi);
            write_i(ctx, inst, r, guard)?;
        }
        "v_cvt_f32_f64" => {
            let (lo, hi) = f64_pair(ctx, inst, 0)?;
            let bits = f64_to_f32_bits(ctx, lo, hi);
            let r = ctx.as_f32(bits);
            write_f(ctx, inst, r, guard)?;
        }
        "v_cvt_f64_f32" => {
            ctx.b.require_cap(cap::FLOAT64);
            let a = fsrc(ctx, inst, 0)?;
            let f64_ty = ctx.b.ty_f64();
            let r = ctx.b.emit_res(ctx.cur, op::F_CONVERT, f64_ty, &[a]);
            write_f64(ctx, inst, r, guard)?;
        }
        "v_cvt_f64_i32" | "v_cvt_f64_u32" => {
            ctx.b.require_cap(cap::FLOAT64);
            let a = src(ctx, inst, 0)?;
            let f64_ty = ctx.b.ty_f64();
            let opc = if name == "v_cvt_f64_i32" {
                op::CONVERT_S_TO_F
            } else {
                op::CONVERT_U_TO_F
            };
            let r = ctx.b.emit_res(ctx.cur, opc, f64_ty, &[a]);
            write_f64(ctx, inst, r, guard)?;
        }
        "v_cvt_i32_f64" | "v_cvt_u32_f64" => {
            ctx.b.require_cap(cap::FLOAT64);
            let a = f64_src(ctx, inst, 0)?;
            let r = if name == "v_cvt_u32_f64" {
                f64_to_u32_sat(ctx, a)
            } else {
                f64_to_i32_sat(ctx, a)
            };
            write_i(ctx, inst, r, guard)?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

pub(super) fn lower_valu(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        return Ok(false);
    };
    let name = inst.name();
    if matches!(
        name,
        "v_readlane_b32"
            | "v_writelane_b32"
            | "v_readfirstlane_b32"
            | "v_permlane16_b32"
            | "v_permlanex16_b32"
            | "v_mbcnt_lo_u32_b32"
            | "v_mbcnt_hi_u32_b32"
    ) || name.starts_with("v_interp_")
        || name.starts_with("v_cvt_")
        || name.starts_with("v_pk_")
        || name == "v_pack_b32_f16"
    {
        return Ok(false);
    }

    if ctx
        .res
        .waterfall
        .compares
        .contains(&(ctx.cur_ir, ctx.cur_inst))
    {
        let t = ctx.b.const_bool(true);
        lane_bits_for(ctx, inst, t);
        return Ok(true);
    }
    if let Some(rest) = name.strip_prefix("v_cmp_").or(name.strip_prefix("v_cmpx_")) {
        if v.dpp.is_some() {
            return Err("a compare with DPP");
        }
        lower_compare(ctx, inst, rest)?;
        return Ok(true);
    }

    let guard = ctx.guard(ctx.cur_ir, ctx.cur_inst);
    if lower_valu16(ctx, inst, name, guard)? {
        return Ok(true);
    }
    if lower_valu_f64(ctx, inst, name, guard)? {
        return Ok(true);
    }

    match name {
        "v_mov_b32" => {
            if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
                let a = fsrc(ctx, inst, 0)?;
                write_f(ctx, inst, a, guard)?;
            } else {
                let a = src(ctx, inst, 0)?;
                write_i(ctx, inst, a, guard)?;
            }
        }
        "v_swap_b32" => {
            let (Some(&Operand::Vector { reg: sreg, .. }), Some(Operand::Vector { reg: dreg, .. })) =
                (v.src.first(), v.dst)
            else {
                return Err("v_swap_b32");
            };
            let a = ctx.u32_of(inst.read(Reg::V(dreg)).ok_or("v_swap_b32")?)?;
            let b = ctx.u32_of(inst.read(Reg::V(sreg)).ok_or("v_swap_b32")?)?;
            ctx.write_guarded(inst, Reg::V(dreg), b, guard);
            if dreg != sreg {
                ctx.write_guarded(inst, Reg::V(sreg), a, guard);
            }
        }
        "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" => {
            let m0 = ctx.u32_of(inst.read(Reg::S(M0)).ok_or("M0")?)?;
            let (Some(&Operand::Vector { reg: sreg, .. }), Some(Operand::Vector { reg: dreg, .. })) =
                (v.src.first(), v.dst)
            else {
                return Err("an M0-relative move");
            };
            let value = if name != "v_movreld_b32" {
                let mut r = ctx.b.const_u32(0);
                for k in 0..=255u8.saturating_sub(sreg) {
                    let Some(x) = inst.read(Reg::V(sreg + k)) else {
                        break;
                    };
                    let x = ctx.u32_of(x)?;
                    let kk = ctx.b.const_u32(u32::from(k));
                    let is = cmp_u32(ctx, op::I_EQUAL, m0, kk);
                    r = sel_u32(ctx, is, x, r);
                }
                r
            } else {
                src(ctx, inst, 0)?
            };
            if name == "v_movrels_b32" {
                write_i(ctx, inst, value, guard)?;
            } else {
                for k in 0..=255u8.saturating_sub(dreg) {
                    if inst.write(Reg::V(dreg + k)).is_none() {
                        break;
                    }
                    let old = match inst.read(Reg::V(dreg + k)) {
                        Some(o) => ctx.u32_of(o)?,
                        None => ctx.b.const_u32(0),
                    };
                    let kk = ctx.b.const_u32(u32::from(k));
                    let is = cmp_u32(ctx, op::I_EQUAL, m0, kk);
                    let x = sel_u32(ctx, is, value, old);
                    ctx.write_guarded(inst, Reg::V(dreg + k), x, guard);
                }
            }
        }
        "v_cndmask_b32" => {
            let cond = read_mask_bit(ctx, inst, v.src.get(2))?;
            if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
                let a = fsrc(ctx, inst, 0)?;
                let b = fsrc(ctx, inst, 1)?;
                let r = sel_f32(ctx, cond, b, a);
                write_f(ctx, inst, r, guard)?;
            } else {
                let a = src(ctx, inst, 0)?;
                let b = src(ctx, inst, 1)?;
                let r = sel_u32(ctx, cond, b, a);
                write_i(ctx, inst, r, guard)?;
            }
        }
        "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32"
        | "v_max_f32" | "v_min_f32" => {
            let a = fsrc(ctx, inst, 0)?;
            let b = fsrc(ctx, inst, 1)?;
            let r = match name {
                "v_add_f32" => bin_f32(ctx, op::F_ADD, a, b),
                "v_sub_f32" => bin_f32(ctx, op::F_SUB, a, b),
                "v_subrev_f32" => bin_f32(ctx, op::F_SUB, b, a),
                "v_mul_f32" => bin_f32(ctx, op::F_MUL, a, b),
                "v_mul_legacy_f32" => legacy_mul(ctx, inst, a, b),
                "v_max_f32" => max_min_f32(ctx, true, a, b),
                _ => max_min_f32(ctx, false, a, b),
            };
            write_f(ctx, inst, r, guard)?;
        }
        "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" => {
            let a = fsrc(ctx, inst, 0)?;
            let b = fsrc(ctx, inst, 1)?;
            let c = fsrc(ctx, inst, 2)?;
            let r = glsl_f32(ctx, glsl_op::FMA, &[a, b, c]);
            write_f(ctx, inst, r, guard)?;
        }
        "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32" => {
            let a = fsrc(ctx, inst, 0)?;
            let b = fsrc(ctx, inst, 1)?;
            let Some(Operand::Vector { reg, .. }) = v.dst else {
                return Err("an accumulator");
            };
            let acc_v = inst.read(Reg::V(reg)).ok_or("an accumulator")?;
            let acc = match ctx.floats.get(&acc_v).copied() {
                Some(x) => x,
                None => {
                    let u = ctx.u32_of(acc_v)?;
                    ctx.as_f32(u)
                }
            };
            let r = match name {
                "v_fmac_f32" => glsl_f32(ctx, glsl_op::FMA, &[a, b, acc]),
                "v_mac_f32" => {
                    let m = bin_f32(ctx, op::F_MUL, a, b);
                    bin_f32(ctx, op::F_ADD, m, acc)
                }
                _ => {
                    let m = legacy_mul(ctx, inst, a, b);
                    bin_f32(ctx, op::F_ADD, m, acc)
                }
            };
            write_f(ctx, inst, r, guard)?;
        }
        "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" | "v_mad_legacy_f32" => {
            let a = fsrc(ctx, inst, 0)?;
            let b = fsrc(ctx, inst, 1)?;
            let c = fsrc(ctx, inst, 2)?;
            let m = if name == "v_mad_legacy_f32" {
                legacy_mul(ctx, inst, a, b)
            } else {
                bin_f32(ctx, op::F_MUL, a, b)
            };
            let r = bin_f32(ctx, op::F_ADD, m, c);
            write_f(ctx, inst, r, guard)?;
        }
        "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
            let mut xs = [0u32; 3];
            for i in 0..3 {
                let oper = v.src.get(i).ok_or("a missing operand")?;
                let mut x = if v.opsel_hi >> i & 1 != 0 {
                    let x = f16_operand(ctx, inst, oper)?;
                    let h = if v.opsel >> i & 1 != 0 {
                        let k16 = ctx.b.const_u32(16);
                        bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, x, k16)
                    } else {
                        x
                    };
                    f16_to_f32(ctx, h)
                } else {
                    let x = operand(ctx, inst, oper)?;
                    ctx.as_f32(x)
                };
                if v.neg_hi >> i & 1 != 0 {
                    x = glsl_f32(ctx, glsl_op::F_ABS, &[x]);
                }
                if v.neg >> i & 1 != 0 {
                    let f32_ty = ctx.b.ty_f32();
                    x = ctx.b.emit_res(ctx.cur, op::F_NEGATE, f32_ty, &[x]);
                }
                xs[i] = x;
            }
            let mut r = glsl_f32(ctx, glsl_op::FMA, &[xs[0], xs[1], xs[2]]);
            if name == "v_fma_mix_f32" {
                write_f(ctx, inst, r, guard)?;
            } else {
                if v.clamp {
                    let z = ctx.b.const_f32(0);
                    let one = ctx.b.const_f32(1.0f32.to_bits());
                    r = glsl_f32(ctx, glsl_op::N_CLAMP, &[r, z, one]);
                }
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a mixed-precision result");
                };
                let old = match inst.read(Reg::V(reg)).map(|o| ctx.u32_of(o)) {
                    Some(Ok(o)) => o,
                    _ => ctx.b.const_u32(0),
                };
                let h = f16_narrow(ctx, r);
                let (keep, h) = if name == "v_fma_mixhi_f16" {
                    let k16 = ctx.b.const_u32(16);
                    (0xFFFFu32, bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, h, k16))
                } else {
                    (0xFFFF_0000u32, h)
                };
                let keep_c = ctx.b.const_u32(keep);
                let old = bin_u32(ctx, op::BITWISE_AND, old, keep_c);
                let out = bin_u32(ctx, op::BITWISE_OR, old, h);
                ctx.write_guarded(inst, Reg::V(reg), out, guard);
            }
        }
        "v_max3_f32" | "v_min3_f32" | "v_med3_f32" => {
            let a = fsrc(ctx, inst, 0)?;
            let b = fsrc(ctx, inst, 1)?;
            let c = fsrc(ctx, inst, 2)?;
            let r = match name {
                "v_max3_f32" => {
                    let t = max_min_f32(ctx, true, a, b);
                    max_min_f32(ctx, true, t, c)
                }
                "v_min3_f32" => {
                    let t = max_min_f32(ctx, false, a, b);
                    max_min_f32(ctx, false, t, c)
                }
                _ => med3_f32(ctx, a, b, c),
            };
            write_f(ctx, inst, r, guard)?;
        }
        "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32" => {
            let x = fsrc(ctx, inst, 0)?;
            let y = fsrc(ctx, inst, 1)?;
            let z = fsrc(ctx, inst, 2)?;
            let ax = glsl_f32(ctx, glsl_op::F_ABS, &[x]);
            let ay = glsl_f32(ctx, glsl_op::F_ABS, &[y]);
            let az = glsl_f32(ctx, glsl_op::F_ABS, &[z]);
            let zx = cmp_f32(ctx, op::F_ORD_GREATER_THAN_EQUAL, az, ax);
            let zy = cmp_f32(ctx, op::F_ORD_GREATER_THAN_EQUAL, az, ay);
            let zmaj = bin_bool(ctx, op::LOGICAL_AND, zx, zy);
            let ymaj = cmp_f32(ctx, op::F_ORD_GREATER_THAN_EQUAL, ay, ax);
            let zero = ctx.b.const_f32(0);
            let f32_ty = ctx.b.ty_f32();
            let pick = |c: &mut LowerCtx<'_>, zv: SpvId, yv: SpvId, xv: SpvId| {
                let t = sel_f32(c, ymaj, yv, xv);
                sel_f32(c, zmaj, zv, t)
            };
            let r = match name {
                "v_cubeid_f32" => {
                    let nz = cmp_f32(ctx, op::F_ORD_LESS_THAN, z, zero);
                    let ny = cmp_f32(ctx, op::F_ORD_LESS_THAN, y, zero);
                    let nx = cmp_f32(ctx, op::F_ORD_LESS_THAN, x, zero);
                    let f5 = ctx.b.const_f32(5.0f32.to_bits());
                    let f4 = ctx.b.const_f32(4.0f32.to_bits());
                    let f3 = ctx.b.const_f32(3.0f32.to_bits());
                    let f2 = ctx.b.const_f32(2.0f32.to_bits());
                    let f1 = ctx.b.const_f32(1.0f32.to_bits());
                    let zf = sel_f32(ctx, nz, f5, f4);
                    let yf = sel_f32(ctx, ny, f3, f2);
                    let xf = sel_f32(ctx, nx, f1, zero);
                    pick(ctx, zf, yf, xf)
                }
                "v_cubesc_f32" => {
                    let nz = cmp_f32(ctx, op::F_ORD_LESS_THAN, z, zero);
                    let nx = cmp_f32(ctx, op::F_ORD_LESS_THAN, x, zero);
                    let mx = ctx.b.emit_res(ctx.cur, op::F_NEGATE, f32_ty, &[x]);
                    let mz = ctx.b.emit_res(ctx.cur, op::F_NEGATE, f32_ty, &[z]);
                    let zf = sel_f32(ctx, nz, mx, x);
                    let xf = sel_f32(ctx, nx, z, mz);
                    pick(ctx, zf, x, xf)
                }
                "v_cubetc_f32" => {
                    let ny = cmp_f32(ctx, op::F_ORD_LESS_THAN, y, zero);
                    let my = ctx.b.emit_res(ctx.cur, op::F_NEGATE, f32_ty, &[y]);
                    let mz = ctx.b.emit_res(ctx.cur, op::F_NEGATE, f32_ty, &[z]);
                    let yf = sel_f32(ctx, ny, mz, z);
                    pick(ctx, my, yf, my)
                }
                _ => {
                    let t = pick(ctx, z, y, x);
                    let two = ctx.b.const_f32(2.0f32.to_bits());
                    bin_f32(ctx, op::F_MUL, t, two)
                }
            };
            write_f(ctx, inst, r, guard)?;
        }
        "v_rcp_f32" | "v_rcp_iflag_f32" => {
            let a = fsrc(ctx, inst, 0)?;
            let one = ctx.b.const_f32(1.0f32.to_bits());
            let r = bin_f32(ctx, op::F_DIV, one, a);
            write_f(ctx, inst, r, guard)?;
        }
        "v_rsq_f32" | "v_sqrt_f32" | "v_log_f32" | "v_exp_f32" | "v_fract_f32" | "v_trunc_f32"
        | "v_floor_f32" | "v_ceil_f32" | "v_rndne_f32" | "v_sin_f32" | "v_cos_f32" => {
            let a = fsrc(ctx, inst, 0)?;
            let r = match name {
                "v_rsq_f32" => glsl_f32(ctx, glsl_op::INVERSE_SQRT, &[a]),
                "v_sqrt_f32" => glsl_f32(ctx, glsl_op::SQRT, &[a]),
                "v_log_f32" => glsl_f32(ctx, glsl_op::LOG2, &[a]),
                "v_exp_f32" => glsl_f32(ctx, glsl_op::EXP2, &[a]),
                "v_trunc_f32" => glsl_f32(ctx, glsl_op::TRUNC, &[a]),
                "v_floor_f32" => glsl_f32(ctx, glsl_op::FLOOR, &[a]),
                "v_ceil_f32" => glsl_f32(ctx, glsl_op::CEIL, &[a]),
                "v_rndne_f32" => glsl_f32(ctx, glsl_op::ROUND_EVEN, &[a]),
                "v_fract_f32" => fract_f32(ctx, a, 1.0, f32::from_bits(0x3F7F_FFFF)),
                "v_sin_f32" => trig_turns(ctx, a, false),
                _ => trig_turns(ctx, a, true),
            };
            write_f(ctx, inst, r, guard)?;
        }
        "v_frexp_exp_i32_f32" | "v_frexp_mant_f32" => {
            let a = fsrc(ctx, inst, 0)?;
            let f32_ty = ctx.b.ty_f32();
            let i32_ty = ctx.b.ty_i32();
            let st_ty = ctx.b.ty(TypeKey::Struct {
                fields: vec![f32_ty, i32_ty],
                block: false,
                offsets: Vec::new(),
            });
            let pair = ctx.b.emit_glsl(ctx.cur, glsl_op::FREXP_STRUCT, st_ty, &[a]);
            if name == "v_frexp_mant_f32" {
                let m = ctx
                    .b
                    .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[pair, 0]);
                write_f(ctx, inst, m, guard)?;
            } else {
                let e = ctx
                    .b
                    .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, i32_ty, &[pair, 1]);
                let eu = ctx.as_u32(e);
                write_i(ctx, inst, eu, guard)?;
            }
        }
        "v_ldexp_f32" => {
            let a = fsrc(ctx, inst, 0)?;
            let e = src(ctx, inst, 1)?;
            let ei = ctx.as_i32(e);
            let r = glsl_f32(ctx, glsl_op::LDEXP, &[a, ei]);
            write_f(ctx, inst, r, guard)?;
        }
        "v_div_scale_f32" => lower_div_scale_f32(ctx, inst, guard)?,
        "v_div_fmas_f32" => lower_div_fmas_f32(ctx, inst, guard)?,
        "v_div_fixup_f32" => lower_div_fixup_f32(ctx, inst, guard)?,
        "v_mad_u64_u32" | "v_mad_i64_i32" => {
            let signed = name == "v_mad_i64_i32";
            let a = src(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let c64 = src64(ctx, inst, 2)?;
            let u64_ty = ctx.b.ty_u64();
            let ext_op = if signed { op::S_CONVERT } else { op::U_CONVERT };
            let a64 = ctx.b.emit_res(ctx.cur, ext_op, u64_ty, &[a]);
            let b64 = ctx.b.emit_res(ctx.cur, ext_op, u64_ty, &[b]);
            let prod = ctx.b.emit_res(ctx.cur, op::I_MUL, u64_ty, &[a64, b64]);
            let r = ctx.b.emit_res(ctx.cur, op::I_ADD, u64_ty, &[prod, c64]);
            let bool_ty = ctx.b.ty_bool();
            let carry = if signed {
                let x0 = ctx.b.emit_res(ctx.cur, op::BITWISE_XOR, u64_ty, &[prod, r]);
                let x1 = ctx.b.emit_res(ctx.cur, op::BITWISE_XOR, u64_ty, &[c64, r]);
                let ov = ctx.b.emit_res(ctx.cur, op::BITWISE_AND, u64_ty, &[x0, x1]);
                let zero64 = ctx.b.const_u64(0);
                ctx.b.emit_res(ctx.cur, op::S_LESS_THAN, bool_ty, &[ov, zero64])
            } else {
                ctx.b.emit_res(ctx.cur, op::U_LESS_THAN, bool_ty, &[r, c64])
            };
            write_u64(ctx, inst, r, guard)?;
            write_carry_out(ctx, inst, v.carry, carry);
        }
        "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => {
            let n = src(ctx, inst, 0)?;
            let x = src64(ctx, inst, 1)?;
            let u64_ty = ctx.b.ty_u64();
            let k63 = ctx.b.const_u32(63);
            let n = bin_u32(ctx, op::BITWISE_AND, n, k63);
            let n64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[n]);
            let opc = match name {
                "v_lshlrev_b64" => op::SHIFT_LEFT_LOGICAL,
                "v_lshrrev_b64" => op::SHIFT_RIGHT_LOGICAL,
                _ => op::SHIFT_RIGHT_ARITHMETIC,
            };
            let r = ctx.b.emit_res(ctx.cur, opc, u64_ty, &[x, n64]);
            write_u64(ctx, inst, r, guard)?;
        }
        "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32"
        | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
            let mut a = src(ctx, inst, 0)?;
            let mut b = src(ctx, inst, 1)?;
            if name.contains("subrev") {
                std::mem::swap(&mut a, &mut b);
            }
            let cin = if name.ends_with("_ci_u32") {
                Some(read_mask_bit(ctx, inst, v.src.get(2))?)
            } else {
                None
            };
            let (r, carry) = add_sub_carry(ctx, name.starts_with("v_add"), a, b, cin);
            write_i(ctx, inst, r, guard)?;
            write_carry_out(ctx, inst, v.carry, carry);
        }
        "v_qsad_pk_u16_u8" => {
            let a = src64(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let c64 = src64(ctx, inst, 2)?;
            let r = lower_qsad(ctx, a, b, c64);
            write_u64(ctx, inst, r, guard)?;
        }
        _ => {
            let Some(r) = lower_valu_int(ctx, inst, name)? else {
                return Ok(false);
            };
            write_i(ctx, inst, r, guard)?;
        }
    }
    Ok(true)
}

fn lower_valu_int(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    name: &'static str,
) -> Result<Option<SpvId>, &'static str> {
    let m31 = |c: &mut LowerCtx<'_>, x: SpvId| {
        let k31 = c.b.const_u32(31);
        bin_u32(c, op::BITWISE_AND, x, k31)
    };
    let r = match name {
        "v_and_b32" | "v_or_b32" | "v_xor_b32" | "v_add_nc_u32" | "v_sub_nc_u32"
        | "v_subrev_nc_u32" | "v_mul_lo_u32" => {
            let a = src(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let (opc, a, b) = match name {
                "v_and_b32" => (op::BITWISE_AND, a, b),
                "v_or_b32" => (op::BITWISE_OR, a, b),
                "v_xor_b32" => (op::BITWISE_XOR, a, b),
                "v_add_nc_u32" => (op::I_ADD, a, b),
                "v_sub_nc_u32" => (op::I_SUB, a, b),
                "v_subrev_nc_u32" => (op::I_SUB, b, a),
                _ => (op::I_MUL, a, b),
            };
            bin_u32(ctx, opc, a, b)
        }
        "v_xnor_b32" => {
            let a = src(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let x = bin_u32(ctx, op::BITWISE_XOR, a, b);
            let u32_ty = ctx.b.ty_u32();
            ctx.b.emit_res(ctx.cur, op::NOT, u32_ty, &[x])
        }
        "v_not_b32" => {
            let a = src(ctx, inst, 0)?;
            let u32_ty = ctx.b.ty_u32();
            ctx.b.emit_res(ctx.cur, op::NOT, u32_ty, &[a])
        }
        "v_lshlrev_b32" | "v_lshrrev_b32" | "v_ashrrev_i32" => {
            let sh = src(ctx, inst, 0)?;
            let a = src(ctx, inst, 1)?;
            let sh = m31(ctx, sh);
            let opc = match name {
                "v_lshlrev_b32" => op::SHIFT_LEFT_LOGICAL,
                "v_lshrrev_b32" => op::SHIFT_RIGHT_LOGICAL,
                _ => op::SHIFT_RIGHT_ARITHMETIC,
            };
            bin_u32(ctx, opc, a, sh)
        }
        "v_lshl_add_u32" | "v_lshl_or_b32" | "v_add_lshl_u32" | "v_and_or_b32" | "v_or3_b32"
        | "v_xad_u32" | "v_add3_u32" | "v_xor3_b32" => {
            let a = src(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let d = src(ctx, inst, 2)?;
            match name {
                "v_lshl_add_u32" | "v_lshl_or_b32" => {
                    let b = m31(ctx, b);
                    let t = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, a, b);
                    let opc = if name == "v_lshl_add_u32" {
                        op::I_ADD
                    } else {
                        op::BITWISE_OR
                    };
                    bin_u32(ctx, opc, t, d)
                }
                "v_add_lshl_u32" => {
                    let t = bin_u32(ctx, op::I_ADD, a, b);
                    let d = m31(ctx, d);
                    bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, t, d)
                }
                _ => {
                    let (o1, o2) = match name {
                        "v_and_or_b32" => (op::BITWISE_AND, op::BITWISE_OR),
                        "v_or3_b32" => (op::BITWISE_OR, op::BITWISE_OR),
                        "v_xad_u32" => (op::BITWISE_XOR, op::I_ADD),
                        "v_add3_u32" => (op::I_ADD, op::I_ADD),
                        _ => (op::BITWISE_XOR, op::BITWISE_XOR),
                    };
                    let t = bin_u32(ctx, o1, a, b);
                    bin_u32(ctx, o2, t, d)
                }
            }
        }
        "v_mul_u32_u24" | "v_mul_i32_i24" => {
            let a = src(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let sh = ctx.b.const_u32(8);
            let rsh = if name == "v_mul_i32_i24" {
                op::SHIFT_RIGHT_ARITHMETIC
            } else {
                op::SHIFT_RIGHT_LOGICAL
            };
            let a = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, a, sh);
            let a = bin_u32(ctx, rsh, a, sh);
            let b = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, b, sh);
            let b = bin_u32(ctx, rsh, b, sh);
            bin_u32(ctx, op::I_MUL, a, b)
        }
        "v_mad_u32_u24" | "v_mad_i32_i24" => {
            let a = src(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let d = src(ctx, inst, 2)?;
            let sh = ctx.b.const_u32(8);
            let rsh = if name == "v_mad_i32_i24" {
                op::SHIFT_RIGHT_ARITHMETIC
            } else {
                op::SHIFT_RIGHT_LOGICAL
            };
            let a = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, a, sh);
            let a = bin_u32(ctx, rsh, a, sh);
            let b = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, b, sh);
            let b = bin_u32(ctx, rsh, b, sh);
            let m = bin_u32(ctx, op::I_MUL, a, b);
            bin_u32(ctx, op::I_ADD, m, d)
        }
        "v_bfe_u32" | "v_bfe_i32" => {
            let a = src(ctx, inst, 0)?;
            let off = src(ctx, inst, 1)?;
            let w = src(ctx, inst, 2)?;
            let w = m31(ctx, w);
            bfe(ctx, a, off, w, name == "v_bfe_i32")
        }
        "v_bfi_b32" => {
            let m = src(ctx, inst, 0)?;
            let a = src(ctx, inst, 1)?;
            let b = src(ctx, inst, 2)?;
            let u32_ty = ctx.b.ty_u32();
            let nm = ctx.b.emit_res(ctx.cur, op::NOT, u32_ty, &[m]);
            let x = bin_u32(ctx, op::BITWISE_AND, m, a);
            let y = bin_u32(ctx, op::BITWISE_AND, nm, b);
            bin_u32(ctx, op::BITWISE_OR, x, y)
        }
        "v_bfm_b32" => {
            let a = src(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let one = ctx.b.const_u32(1);
            let a = m31(ctx, a);
            let b = m31(ctx, b);
            let m = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, one, a);
            let m = bin_u32(ctx, op::I_SUB, m, one);
            bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, m, b)
        }
        "v_bfrev_b32" => {
            let a = src(ctx, inst, 0)?;
            let u32_ty = ctx.b.ty_u32();
            ctx.b.emit_res(ctx.cur, op::BIT_REVERSE, u32_ty, &[a])
        }
        "v_bcnt_u32_b32" => {
            let a = src(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let u32_ty = ctx.b.ty_u32();
            let n = ctx.b.emit_res(ctx.cur, op::BIT_COUNT, u32_ty, &[a]);
            bin_u32(ctx, op::I_ADD, n, b)
        }
        "v_ffbh_u32" | "v_ffbh_i32" => {
            let a = src(ctx, inst, 0)?;
            first_bit_hi(ctx, a, name == "v_ffbh_i32")
        }
        "v_ffbl_b32" => {
            let a = src(ctx, inst, 0)?;
            glsl_u32(ctx, glsl_op::FIND_I_LSB, &[a])
        }
        "v_max_i32" | "v_min_i32" | "v_max_u32" | "v_min_u32" => {
            let a = src(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let gop = match name {
                "v_max_i32" => glsl_op::S_MAX,
                "v_min_i32" => glsl_op::S_MIN,
                "v_max_u32" => glsl_op::U_MAX,
                _ => glsl_op::U_MIN,
            };
            glsl_u32(ctx, gop, &[a, b])
        }
        "v_min3_i32" | "v_max3_i32" | "v_min3_u32" | "v_max3_u32" | "v_med3_i32" | "v_med3_u32" => {
            let a = src(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let d = src(ctx, inst, 2)?;
            let (min_op, max_op) = if name.ends_with("i32") {
                (glsl_op::S_MIN, glsl_op::S_MAX)
            } else {
                (glsl_op::U_MIN, glsl_op::U_MAX)
            };
            match &name[2..6] {
                "min3" => {
                    let t = glsl_u32(ctx, min_op, &[a, b]);
                    glsl_u32(ctx, min_op, &[t, d])
                }
                "max3" => {
                    let t = glsl_u32(ctx, max_op, &[a, b]);
                    glsl_u32(ctx, max_op, &[t, d])
                }
                _ => {
                    let lo = glsl_u32(ctx, min_op, &[a, b]);
                    let hi = glsl_u32(ctx, max_op, &[a, b]);
                    let t = glsl_u32(ctx, min_op, &[hi, d]);
                    glsl_u32(ctx, max_op, &[lo, t])
                }
            }
        }
        "v_mul_hi_u32" | "v_mul_hi_i32" => {
            let a = src(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            mul_hi(ctx, a, b, name == "v_mul_hi_i32")
        }
        "v_alignbit_b32" | "v_alignbyte_b32" => {
            let a = src(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let sh = src(ctx, inst, 2)?;
            let sh = if name == "v_alignbyte_b32" {
                let k3 = ctx.b.const_u32(3);
                let t = bin_u32(ctx, op::BITWISE_AND, sh, k3);
                bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, t, k3)
            } else {
                m31(ctx, sh)
            };
            let k32 = ctx.b.const_u32(32);
            let lo = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, b, sh);
            let left = bin_u32(ctx, op::I_SUB, k32, sh);
            let left = m31(ctx, left);
            let hi = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, a, left);
            let zero = ctx.b.const_u32(0);
            let none = cmp_u32(ctx, op::I_EQUAL, sh, zero);
            let hi = sel_u32(ctx, none, zero, hi);
            bin_u32(ctx, op::BITWISE_OR, lo, hi)
        }
        "v_perm_b32" => lower_perm_b32(ctx, inst)?,
        "v_sad_u8" | "v_sad_hi_u8" | "v_msad_u8" => {
            let a = src(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let acc = src(ctx, inst, 2)?;
            let sum = sad_bytes(ctx, a, b, name == "v_msad_u8");
            let sum = if name == "v_sad_hi_u8" {
                let k16 = ctx.b.const_u32(16);
                bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, sum, k16)
            } else {
                sum
            };
            bin_u32(ctx, op::I_ADD, sum, acc)
        }
        "v_sad_u16" => {
            let a = src(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let acc = src(ctx, inst, 2)?;
            let m16 = ctx.b.const_u32(0xFFFF);
            let k16 = ctx.b.const_u32(16);
            let a0 = bin_u32(ctx, op::BITWISE_AND, a, m16);
            let b0 = bin_u32(ctx, op::BITWISE_AND, b, m16);
            let a1 = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, a, k16);
            let b1 = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, b, k16);
            let d0 = uabs_diff(ctx, a0, b0);
            let d1 = uabs_diff(ctx, a1, b1);
            let s = bin_u32(ctx, op::I_ADD, d0, d1);
            bin_u32(ctx, op::I_ADD, s, acc)
        }
        "v_sad_u32" => {
            let a = src(ctx, inst, 0)?;
            let b = src(ctx, inst, 1)?;
            let acc = src(ctx, inst, 2)?;
            let d = uabs_diff(ctx, a, b);
            bin_u32(ctx, op::I_ADD, d, acc)
        }
        _ => return Ok(None),
    };
    Ok(Some(r))
}

fn lower_valu16(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    name: &'static str,
    guard: Option<SpvId>,
) -> Result<bool, &'static str> {
    const FLOAT2: &[&str] = &[
        "v_add_f16",
        "v_sub_f16",
        "v_subrev_f16",
        "v_mul_f16",
        "v_max_f16",
        "v_min_f16",
    ];
    const FLOAT3: &[&str] = &[
        "v_fma_f16",
        "v_mad_f16",
        "v_fmac_f16",
        "v_mac_f16",
        "v_fmaak_f16",
        "v_fmamk_f16",
        "v_madak_f16",
        "v_madmk_f16",
        "v_max3_f16",
        "v_min3_f16",
        "v_med3_f16",
    ];
    const FLOAT1: &[&str] = &[
        "v_rcp_f16",
        "v_sqrt_f16",
        "v_rsq_f16",
        "v_log_f16",
        "v_exp_f16",
        "v_fract_f16",
        "v_trunc_f16",
        "v_floor_f16",
        "v_ceil_f16",
        "v_rndne_f16",
        "v_sin_f16",
        "v_cos_f16",
    ];
    const INT: &[&str] = &[
        "v_add_nc_u16",
        "v_sub_nc_u16",
        "v_subrev_nc_u16",
        "v_mul_lo_u16",
        "v_lshlrev_b16",
        "v_lshrrev_b16",
        "v_ashrrev_i16",
        "v_max_u16",
        "v_max_i16",
        "v_min_u16",
        "v_min_i16",
    ];

    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };

    let finish_f16 = |c: &mut LowerCtx<'_>, f: SpvId| -> Result<(), &'static str> {
        let f = apply_f32_out_mods(c, v.omod, v.clamp, f);
        let h = f16_narrow(c, f);
        write_half(c, inst, h, guard)
    };

    if FLOAT2.contains(&name) {
        let a = half_fsrc(ctx, inst, 0)?;
        let b = half_fsrc(ctx, inst, 1)?;
        let r = match name {
            "v_add_f16" => bin_f32(ctx, op::F_ADD, a, b),
            "v_sub_f16" => bin_f32(ctx, op::F_SUB, a, b),
            "v_subrev_f16" => bin_f32(ctx, op::F_SUB, b, a),
            "v_mul_f16" => bin_f32(ctx, op::F_MUL, a, b),
            "v_max_f16" => max_min_f32(ctx, true, a, b),
            _ => max_min_f32(ctx, false, a, b),
        };
        finish_f16(ctx, r)?;
        return Ok(true);
    }
    if FLOAT3.contains(&name) {
        let a = half_fsrc(ctx, inst, 0)?;
        let b = half_fsrc(ctx, inst, 1)?;
        let acc = if matches!(name, "v_fmac_f16" | "v_mac_f16") {
            let Some(Operand::Vector { reg, .. }) = v.dst else {
                return Err("an accumulator");
            };
            let x = ctx.u32_of(inst.read(Reg::V(reg)).ok_or("an accumulator")?)?;
            let x = if v.opsel >> 3 & 1 != 0 {
                let k16 = ctx.b.const_u32(16);
                bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, x, k16)
            } else {
                x
            };
            let m = ctx.b.const_u32(0xFFFF);
            let x = bin_u32(ctx, op::BITWISE_AND, x, m);
            f16_to_f32(ctx, x)
        } else {
            half_fsrc(ctx, inst, 2)?
        };
        let r = match name {
            "v_fma_f16" | "v_fmac_f16" | "v_fmaak_f16" | "v_fmamk_f16" => {
                glsl_f32(ctx, glsl_op::FMA, &[a, b, acc])
            }
            "v_mad_f16" | "v_mac_f16" | "v_madak_f16" | "v_madmk_f16" => {
                let m = bin_f32(ctx, op::F_MUL, a, b);
                bin_f32(ctx, op::F_ADD, m, acc)
            }
            "v_max3_f16" => {
                let t = max_min_f32(ctx, true, a, b);
                max_min_f32(ctx, true, t, acc)
            }
            "v_min3_f16" => {
                let t = max_min_f32(ctx, false, a, b);
                max_min_f32(ctx, false, t, acc)
            }
            _ => med3_f32(ctx, a, b, acc),
        };
        finish_f16(ctx, r)?;
        return Ok(true);
    }
    if FLOAT1.contains(&name) {
        let a = half_fsrc(ctx, inst, 0)?;
        let r = match name {
            "v_rcp_f16" => {
                let one = ctx.b.const_f32(1.0f32.to_bits());
                bin_f32(ctx, op::F_DIV, one, a)
            }
            "v_sqrt_f16" => glsl_f32(ctx, glsl_op::SQRT, &[a]),
            "v_rsq_f16" => glsl_f32(ctx, glsl_op::INVERSE_SQRT, &[a]),
            "v_log_f16" => glsl_f32(ctx, glsl_op::LOG2, &[a]),
            "v_exp_f16" => glsl_f32(ctx, glsl_op::EXP2, &[a]),
            "v_fract_f16" => fract_f32(ctx, a, 1.0 - 1.0 / 4096.0, 1.0 - 1.0 / 2048.0),
            "v_trunc_f16" => glsl_f32(ctx, glsl_op::TRUNC, &[a]),
            "v_floor_f16" => glsl_f32(ctx, glsl_op::FLOOR, &[a]),
            "v_ceil_f16" => glsl_f32(ctx, glsl_op::CEIL, &[a]),
            "v_rndne_f16" => glsl_f32(ctx, glsl_op::ROUND_EVEN, &[a]),
            "v_sin_f16" => trig_turns(ctx, a, false),
            _ => trig_turns(ctx, a, true),
        };
        finish_f16(ctx, r)?;
        return Ok(true);
    }
    if matches!(name, "v_frexp_mant_f16" | "v_frexp_exp_i16_f16") {
        let a = half_fsrc(ctx, inst, 0)?;
        let f32_ty = ctx.b.ty_f32();
        let i32_ty = ctx.b.ty_i32();
        let st_ty = ctx.b.ty(TypeKey::Struct {
            fields: vec![f32_ty, i32_ty],
            block: false,
            offsets: Vec::new(),
        });
        let pair = ctx.b.emit_glsl(ctx.cur, glsl_op::FREXP_STRUCT, st_ty, &[a]);
        if name == "v_frexp_mant_f16" {
            let m = ctx
                .b
                .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[pair, 0]);
            finish_f16(ctx, m)?;
        } else {
            let e = ctx
                .b
                .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, i32_ty, &[pair, 1]);
            let eu = ctx.as_u32(e);
            write_half(ctx, inst, eu, guard)?;
        }
        return Ok(true);
    }
    if name == "v_ldexp_f16" {
        let a = half_fsrc(ctx, inst, 0)?;
        let e = half_src(ctx, inst, 1)?;
        let k16 = ctx.b.const_u32(16);
        let t = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, e, k16);
        let es = bin_u32(ctx, op::SHIFT_RIGHT_ARITHMETIC, t, k16);
        let ei = ctx.as_i32(es);
        let r = glsl_f32(ctx, glsl_op::LDEXP, &[a, ei]);
        finish_f16(ctx, r)?;
        return Ok(true);
    }
    if name == "v_div_fixup_f16" {
        let q = half_fsrc(ctx, inst, 0)?;
        let den = half_fsrc(ctx, inst, 1)?;
        let num = half_fsrc(ctx, inst, 2)?;
        let r = div_fixup_f32_val(ctx, q, den, num);
        finish_f16(ctx, r)?;
        return Ok(true);
    }
    if INT.contains(&name) {
        if v.clamp || v.omod != 0 || v.abs != 0 || v.neg != 0 {
            return Err("modifiers on a 16-bit integer operation");
        }
        let mut a = half_src(ctx, inst, 0)?;
        let mut b = half_src(ctx, inst, 1)?;
        let k16 = ctx.b.const_u32(16);
        let sext16 = |c: &mut LowerCtx<'_>, x: SpvId| {
            let t = bin_u32(c, op::SHIFT_LEFT_LOGICAL, x, k16);
            bin_u32(c, op::SHIFT_RIGHT_ARITHMETIC, t, k16)
        };
        if name.ends_with("_i16") {
            a = sext16(ctx, a);
            b = sext16(ctx, b);
        }
        let r = match name {
            "v_add_nc_u16" => bin_u32(ctx, op::I_ADD, a, b),
            "v_sub_nc_u16" => bin_u32(ctx, op::I_SUB, a, b),
            "v_subrev_nc_u16" => bin_u32(ctx, op::I_SUB, b, a),
            "v_mul_lo_u16" => bin_u32(ctx, op::I_MUL, a, b),
            "v_lshlrev_b16" | "v_lshrrev_b16" | "v_ashrrev_i16" => {
                let k15 = ctx.b.const_u32(15);
                let sh = bin_u32(ctx, op::BITWISE_AND, a, k15);
                let x = if name == "v_ashrrev_i16" {
                    sext16(ctx, b)
                } else {
                    b
                };
                let opc = match name {
                    "v_lshlrev_b16" => op::SHIFT_LEFT_LOGICAL,
                    "v_lshrrev_b16" => op::SHIFT_RIGHT_LOGICAL,
                    _ => op::SHIFT_RIGHT_ARITHMETIC,
                };
                bin_u32(ctx, opc, x, sh)
            }
            "v_max_u16" => glsl_u32(ctx, glsl_op::U_MAX, &[a, b]),
            "v_min_u16" => glsl_u32(ctx, glsl_op::U_MIN, &[a, b]),
            "v_max_i16" => glsl_u32(ctx, glsl_op::S_MAX, &[a, b]),
            _ => glsl_u32(ctx, glsl_op::S_MIN, &[a, b]),
        };
        write_half(ctx, inst, r, guard)?;
        return Ok(true);
    }
    Ok(false)
}

fn lower_packed16(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    op_name: &str,
    guard: Option<SpvId>,
) -> Result<(), &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };
    let float = op_name.ends_with("_f16");
    let n = match op_name {
        "fma_f16" | "mad_u16" | "mad_i16" => 3,
        "add_f16" | "mul_f16" | "min_f16" | "max_f16" | "add_u16" | "sub_u16" | "add_i16"
        | "sub_i16" | "mul_lo_u16" | "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16" | "max_u16"
        | "min_u16" | "max_i16" | "min_i16" => 2,
        _ => return Err("a packed 16-bit operation"),
    };
    if v.omod != 0 || (!float && (v.clamp || v.neg != 0 || v.neg_hi != 0)) {
        return Err("modifiers on a packed integer operation");
    }
    let f32_ty = ctx.b.ty_f32();
    let mut halves = [0u32; 2];
    for (hi_idx, high) in [false, true].into_iter().enumerate() {
        let mut xs = [0u32; 3];
        for k in 0..n {
            let h = packed_src(ctx, inst, k, high, float)?;
            if float {
                let mut f = f16_to_f32(ctx, h);
                let neg = if high { v.neg_hi } else { v.neg };
                if neg >> k & 1 != 0 {
                    f = ctx.b.emit_res(ctx.cur, op::F_NEGATE, f32_ty, &[f]);
                }
                xs[k] = f;
            } else {
                xs[k] = h;
            }
        }
        let r = if float {
            let mut f = match op_name {
                "add_f16" => bin_f32(ctx, op::F_ADD, xs[0], xs[1]),
                "mul_f16" => bin_f32(ctx, op::F_MUL, xs[0], xs[1]),
                "min_f16" => max_min_f32(ctx, false, xs[0], xs[1]),
                "max_f16" => max_min_f32(ctx, true, xs[0], xs[1]),
                _ => glsl_f32(ctx, glsl_op::FMA, &[xs[0], xs[1], xs[2]]),
            };
            if v.clamp {
                let z = ctx.b.const_f32(0);
                let one = ctx.b.const_f32(1.0f32.to_bits());
                f = glsl_f32(ctx, glsl_op::N_CLAMP, &[f, z, one]);
            }
            f16_narrow(ctx, f)
        } else {
            let k16 = ctx.b.const_u32(16);
            let sext16 = |c: &mut LowerCtx<'_>, x: SpvId| {
                let t = bin_u32(c, op::SHIFT_LEFT_LOGICAL, x, k16);
                bin_u32(c, op::SHIFT_RIGHT_ARITHMETIC, t, k16)
            };
            if op_name.ends_with("_i16") {
                for x in xs.iter_mut().take(n) {
                    *x = sext16(ctx, *x);
                }
            }
            match op_name {
                "add_u16" | "add_i16" => bin_u32(ctx, op::I_ADD, xs[0], xs[1]),
                "sub_u16" | "sub_i16" => bin_u32(ctx, op::I_SUB, xs[0], xs[1]),
                "mul_lo_u16" => bin_u32(ctx, op::I_MUL, xs[0], xs[1]),
                "mad_u16" | "mad_i16" => {
                    let m = bin_u32(ctx, op::I_MUL, xs[0], xs[1]);
                    bin_u32(ctx, op::I_ADD, m, xs[2])
                }
                "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16" => {
                    let k15 = ctx.b.const_u32(15);
                    let sh = bin_u32(ctx, op::BITWISE_AND, xs[0], k15);
                    let opc = match op_name {
                        "lshlrev_b16" => op::SHIFT_LEFT_LOGICAL,
                        "lshrrev_b16" => op::SHIFT_RIGHT_LOGICAL,
                        _ => op::SHIFT_RIGHT_ARITHMETIC,
                    };
                    let x = if op_name == "ashrrev_i16" {
                        sext16(ctx, xs[1])
                    } else {
                        xs[1]
                    };
                    bin_u32(ctx, opc, x, sh)
                }
                "max_u16" => glsl_u32(ctx, glsl_op::U_MAX, &[xs[0], xs[1]]),
                "min_u16" => glsl_u32(ctx, glsl_op::U_MIN, &[xs[0], xs[1]]),
                "max_i16" => glsl_u32(ctx, glsl_op::S_MAX, &[xs[0], xs[1]]),
                _ => glsl_u32(ctx, glsl_op::S_MIN, &[xs[0], xs[1]]),
            }
        };
        let m = ctx.b.const_u32(0xFFFF);
        halves[hi_idx] = bin_u32(ctx, op::BITWISE_AND, r, m);
    }
    let k16 = ctx.b.const_u32(16);
    let hi = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, halves[1], k16);
    let r = bin_u32(ctx, op::BITWISE_OR, halves[0], hi);
    let Some(Operand::Vector { reg, .. }) = v.dst else {
        return Err("a packed result outside a VGPR");
    };
    ctx.write_guarded(inst, Reg::V(reg), r, guard);
    Ok(())
}

fn lower_valu_f64(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    name: &'static str,
    guard: Option<SpvId>,
) -> Result<bool, &'static str> {
    if !name.ends_with("_f64") {
        return Ok(false);
    }
    ctx.b.require_cap(cap::FLOAT64);
    let f64_ty = ctx.b.ty_f64();
    let Fields::Valu(v) = &inst.fields else {
        unreachable!()
    };
    match name {
        "v_add_f64" | "v_mul_f64" | "v_min_f64" | "v_max_f64" => {
            let a = f64_src(ctx, inst, 0)?;
            let b = f64_src(ctx, inst, 1)?;
            let r = match name {
                "v_add_f64" => ctx.b.emit_res(ctx.cur, op::F_ADD, f64_ty, &[a, b]),
                "v_mul_f64" => ctx.b.emit_res(ctx.cur, op::F_MUL, f64_ty, &[a, b]),
                "v_max_f64" => ctx.b.emit_glsl(ctx.cur, glsl_op::N_MAX, f64_ty, &[a, b]),
                _ => ctx.b.emit_glsl(ctx.cur, glsl_op::N_MIN, f64_ty, &[a, b]),
            };
            write_f64(ctx, inst, r, guard)?;
        }
        "v_fma_f64" => {
            let a = f64_src(ctx, inst, 0)?;
            let b = f64_src(ctx, inst, 1)?;
            let c = f64_src(ctx, inst, 2)?;
            let r = ctx.b.emit_glsl(ctx.cur, glsl_op::FMA, f64_ty, &[a, b, c]);
            write_f64(ctx, inst, r, guard)?;
        }
        "v_rcp_f64" => {
            let a = f64_src(ctx, inst, 0)?;
            let one = ctx.b.const_f64(1.0f64.to_bits());
            let r = ctx.b.emit_res(ctx.cur, op::F_DIV, f64_ty, &[one, a]);
            write_f64(ctx, inst, r, guard)?;
        }
        "v_rsq_f64" | "v_sqrt_f64" | "v_trunc_f64" | "v_floor_f64" | "v_ceil_f64"
        | "v_rndne_f64" | "v_fract_f64" => {
            let a = f64_src(ctx, inst, 0)?;
            let gop = match name {
                "v_rsq_f64" => glsl_op::INVERSE_SQRT,
                "v_sqrt_f64" => glsl_op::SQRT,
                "v_trunc_f64" => glsl_op::TRUNC,
                "v_floor_f64" => glsl_op::FLOOR,
                "v_ceil_f64" => glsl_op::CEIL,
                "v_rndne_f64" => glsl_op::ROUND_EVEN,
                _ => glsl_op::FRACT,
            };
            let r = ctx.b.emit_glsl(ctx.cur, gop, f64_ty, &[a]);
            write_f64(ctx, inst, r, guard)?;
        }
        "v_ldexp_f64" => {
            let a = f64_src(ctx, inst, 0)?;
            let e = src(ctx, inst, 1)?;
            let ei = ctx.as_i32(e);
            let r = ctx.b.emit_glsl(ctx.cur, glsl_op::LDEXP, f64_ty, &[a, ei]);
            write_f64(ctx, inst, r, guard)?;
        }
        "v_frexp_exp_i32_f64" | "v_frexp_mant_f64" => {
            let a = f64_src(ctx, inst, 0)?;
            let i32_ty = ctx.b.ty_i32();
            let st_ty = ctx.b.ty(TypeKey::Struct {
                fields: vec![f64_ty, i32_ty],
                block: false,
                offsets: Vec::new(),
            });
            let pair = ctx.b.emit_glsl(ctx.cur, glsl_op::FREXP_STRUCT, st_ty, &[a]);
            if name == "v_frexp_mant_f64" {
                let m = ctx
                    .b
                    .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f64_ty, &[pair, 0]);
                write_f64(ctx, inst, m, guard)?;
            } else {
                let e = ctx
                    .b
                    .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, i32_ty, &[pair, 1]);
                let eu = ctx.as_u32(e);
                write_i(ctx, inst, eu, guard)?;
            }
        }
        "v_div_scale_f64" => {
            let a = f64_src(ctx, inst, 0)?;
            let (_, d_hi) = f64_pair(ctx, inst, 1)?;
            let (_, n_hi) = f64_pair(ctx, inst, 2)?;
            let (_, a_hi) = f64_pair(ctx, inst, 0)?;
            let k20 = ctx.b.const_u32(20);
            let k7ff = ctx.b.const_u32(0x7FF);
            let e1_sh = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, n_hi, k20);
            let e1 = bin_u32(ctx, op::BITWISE_AND, e1_sh, k7ff);
            let e2_sh = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, d_hi, k20);
            let e2 = bin_u32(ctx, op::BITWISE_AND, e2_sh, k7ff);
            let k53 = ctx.b.const_u32(53);
            let k1994 = ctx.b.const_u32(1994);
            let k768 = ctx.b.const_u32(768);
            let is_den = cmp_u32(ctx, op::I_EQUAL, a_hi, d_hi);
            let diff = bin_u32(ctx, op::I_SUB, e2, e1);
            let den_tiny = cmp_u32(ctx, op::U_LESS_THAN_EQUAL, e2, k53);
            let den_huge = cmp_u32(ctx, op::U_GREATER_THAN_EQUAL, e2, k1994);
            let num_tiny_e = cmp_u32(ctx, op::U_LESS_THAN_EQUAL, e1, k53);
            let num_huge = cmp_u32(ctx, op::U_GREATER_THAN_EQUAL, e1, k1994);
            let num_gap = cmp_u32(ctx, op::S_GREATER_THAN_EQUAL, diff, k768);
            let not_dh = not_bool(ctx, den_huge);
            let num_gap = bin_bool(ctx, op::LOGICAL_AND, num_gap, not_dh);
            let num_tiny = bin_bool(ctx, op::LOGICAL_OR, num_tiny_e, num_gap);
            let up = sel_bool(ctx, is_den, den_tiny, num_tiny);
            let dn = sel_bool(ctx, is_den, den_huge, num_huge);
            let k_up = ctx.b.const_f64(0x47F0_0000_0000_0000);
            let k_dn = ctx.b.const_f64(0x37F0_0000_0000_0000);
            let a_up = ctx.b.emit_res(ctx.cur, op::F_MUL, f64_ty, &[a, k_up]);
            let a_dn = ctx.b.emit_res(ctx.cur, op::F_MUL, f64_ty, &[a, k_dn]);
            let r = ctx.b.emit_res(ctx.cur, op::SELECT, f64_ty, &[dn, a_dn, a]);
            let r = ctx.b.emit_res(ctx.cur, op::SELECT, f64_ty, &[up, a_up, r]);
            let x_tiny = bin_bool(ctx, op::LOGICAL_NOT_EQUAL, den_tiny, num_tiny);
            let x_huge = bin_bool(ctx, op::LOGICAL_NOT_EQUAL, den_huge, num_huge);
            let uncancelled = bin_bool(ctx, op::LOGICAL_OR, x_tiny, x_huge);
            let flag = sel_bool(ctx, is_den, uncancelled, up);
            write_f64(ctx, inst, r, guard)?;
            write_carry_out(ctx, inst, v.carry, flag);
        }
        "v_div_fmas_f64" => {
            let a = f64_src(ctx, inst, 0)?;
            let b = f64_src(ctx, inst, 1)?;
            let c = f64_src(ctx, inst, 2)?;
            let vcc = read_vcc_bit(ctx, inst)?;
            let tmp = ctx.b.emit_glsl(ctx.cur, glsl_op::FMA, f64_ty, &[a, b, c]);
            let (_, c_hi) = f64_pair(ctx, inst, 2)?;
            let k20 = ctx.b.const_u32(20);
            let k7ff = ctx.b.const_u32(0x7FF);
            let k1024 = ctx.b.const_u32(1024);
            let exp_sh = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, c_hi, k20);
            let exp = bin_u32(ctx, op::BITWISE_AND, exp_sh, k7ff);
            let exp_ge = cmp_u32(ctx, op::U_GREATER_THAN_EQUAL, exp, k1024);
            let k_up = ctx.b.const_f64(0x47F0_0000_0000_0000);
            let k_dn = ctx.b.const_f64(0x37F0_0000_0000_0000);
            let scale = ctx
                .b
                .emit_res(ctx.cur, op::SELECT, f64_ty, &[exp_ge, k_up, k_dn]);
            let scaled = ctx.b.emit_res(ctx.cur, op::F_MUL, f64_ty, &[tmp, scale]);
            let r = ctx
                .b
                .emit_res(ctx.cur, op::SELECT, f64_ty, &[vcc, scaled, tmp]);
            write_f64(ctx, inst, r, guard)?;
        }
        "v_div_fixup_f64" => {
            let q = f64_src(ctx, inst, 0)?;
            let den = f64_src(ctx, inst, 1)?;
            let num = f64_src(ctx, inst, 2)?;
            let bool_ty = ctx.b.ty_bool();
            let d_nan = ctx.b.emit_res(ctx.cur, op::IS_NAN, bool_ty, &[den]);
            let n_nan = ctx.b.emit_res(ctx.cur, op::IS_NAN, bool_ty, &[num]);
            let d_inf = ctx.b.emit_res(ctx.cur, op::IS_INF, bool_ty, &[den]);
            let n_inf = ctx.b.emit_res(ctx.cur, op::IS_INF, bool_ty, &[num]);
            let zero = ctx.b.const_f64(0);
            let d_zero = ctx
                .b
                .emit_res(ctx.cur, op::F_ORD_EQUAL, bool_ty, &[den, zero]);
            let n_zero = ctx
                .b
                .emit_res(ctx.cur, op::F_ORD_EQUAL, bool_ty, &[num, zero]);
            let both_inf = bin_bool(ctx, op::LOGICAL_AND, n_inf, d_inf);
            let both_zero = bin_bool(ctx, op::LOGICAL_AND, n_zero, d_zero);
            let invalid = bin_bool(ctx, op::LOGICAL_OR, both_inf, both_zero);
            let make_inf = bin_bool(ctx, op::LOGICAL_OR, n_inf, d_zero);
            let make_zero = bin_bool(ctx, op::LOGICAL_OR, d_inf, n_zero);
            let qnan = ctx.b.const_f64(0xFFF8_0000_0000_0000);
            let inf = ctx.b.const_f64(0x7FF0_0000_0000_0000);
            let (_, n_hi) = f64_pair(ctx, inst, 2)?;
            let (_, d_hi) = f64_pair(ctx, inst, 1)?;
            let sign_xor = bin_u32(ctx, op::BITWISE_XOR, n_hi, d_hi);
            let ksign = ctx.b.const_u32(0x8000_0000);
            let z_u32 = ctx.b.const_u32(0);
            let sign_bit = bin_u32(ctx, op::BITWISE_AND, sign_xor, ksign);
            let is_neg = cmp_u32(ctx, op::I_NOT_EQUAL, sign_bit, z_u32);
            let abs_q = ctx.b.emit_glsl(ctx.cur, glsl_op::F_ABS, f64_ty, &[q]);
            let neg_q = ctx.b.emit_res(ctx.cur, op::F_NEGATE, f64_ty, &[abs_q]);
            let signed_q = ctx
                .b
                .emit_res(ctx.cur, op::SELECT, f64_ty, &[is_neg, neg_q, abs_q]);
            let neg_inf = ctx.b.const_f64(0xFFF0_0000_0000_0000);
            let signed_inf = ctx
                .b
                .emit_res(ctx.cur, op::SELECT, f64_ty, &[is_neg, neg_inf, inf]);
            let neg_zero = ctx.b.const_f64(0x8000_0000_0000_0000);
            let signed_zero =
                ctx.b
                    .emit_res(ctx.cur, op::SELECT, f64_ty, &[is_neg, neg_zero, zero]);
            let r = ctx.b.emit_res(
                ctx.cur,
                op::SELECT,
                f64_ty,
                &[make_zero, signed_zero, signed_q],
            );
            let r = ctx
                .b
                .emit_res(ctx.cur, op::SELECT, f64_ty, &[make_inf, signed_inf, r]);
            let r = ctx
                .b
                .emit_res(ctx.cur, op::SELECT, f64_ty, &[invalid, qnan, r]);
            let r = ctx
                .b
                .emit_res(ctx.cur, op::SELECT, f64_ty, &[d_nan, qnan, r]);
            let r = ctx
                .b
                .emit_res(ctx.cur, op::SELECT, f64_ty, &[n_nan, qnan, r]);
            write_f64(ctx, inst, r, guard)?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn lower_compare(ctx: &mut LowerCtx<'_>, inst: &Inst, rest: &str) -> Result<(), &'static str> {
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

fn compare_float(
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

fn int_cmp_op(cmp_op: &str, signed: bool) -> Result<u16, &'static str> {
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

fn lower_div_scale_f32(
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

fn lower_div_fmas_f32(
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

fn lower_div_fixup_f32(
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

fn div_fixup_f32_val(ctx: &mut LowerCtx<'_>, q: SpvId, den: SpvId, num: SpvId) -> SpvId {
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

fn lower_perm_b32(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<SpvId, &'static str> {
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

fn lower_qsad(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId, c64: SpvId) -> SpvId {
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

fn sad_bytes(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId, masked: bool) -> SpvId {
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

fn uabs_diff(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId) -> SpvId {
    let hi = glsl_u32(ctx, glsl_op::U_MAX, &[a, b]);
    let lo = glsl_u32(ctx, glsl_op::U_MIN, &[a, b]);
    bin_u32(ctx, op::I_SUB, hi, lo)
}

fn sop_src32(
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

fn sop_half(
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

fn operand(ctx: &mut LowerCtx<'_>, inst: &Inst, oper: &Operand) -> Result<SpvId, &'static str> {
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

fn inline_f16(c: u8) -> u32 {
    [
        0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
    ][usize::from(c - 240)]
}

fn f16_operand(ctx: &mut LowerCtx<'_>, inst: &Inst, oper: &Operand) -> Result<SpvId, &'static str> {
    match *oper {
        Operand::Const(c @ 240..=248) => Ok(ctx.b.const_u32(inline_f16(c))),
        _ => operand(ctx, inst, oper),
    }
}

fn sdwa_src(inst: &Inst, k: usize) -> Option<(u8, bool)> {
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    let s = v.sdwa?;
    let sel = *s.src_sel.get(k)?;
    let sext = s.sext >> k & 1 != 0;
    (sel < 6).then_some((sel, sext))
}

fn sdwa_dst(inst: &Inst) -> Option<(u8, u8)> {
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    let s = v.sdwa?;
    (s.dst_sel < 6).then_some((s.dst_sel, s.dst_unused))
}

fn select_bits(ctx: &mut LowerCtx<'_>, x: SpvId, sel: u8, sext: bool) -> SpvId {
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

fn place_bits(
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

fn src(ctx: &mut LowerCtx<'_>, inst: &Inst, k: usize) -> Result<SpvId, &'static str> {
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

fn fsrc(ctx: &mut LowerCtx<'_>, inst: &Inst, k: usize) -> Result<SpvId, &'static str> {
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

fn same_fsrc(ctx: &LowerCtx<'_>, inst: &Inst, j: usize, k: usize) -> bool {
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

fn half_src(ctx: &mut LowerCtx<'_>, inst: &Inst, k: usize) -> Result<SpvId, &'static str> {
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

fn half_fsrc(ctx: &mut LowerCtx<'_>, inst: &Inst, k: usize) -> Result<SpvId, &'static str> {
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

fn packed_src(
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

fn src64(ctx: &mut LowerCtx<'_>, inst: &Inst, k: usize) -> Result<SpvId, &'static str> {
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

fn f64_pair(ctx: &mut LowerCtx<'_>, inst: &Inst, k: usize) -> Result<(SpvId, SpvId), &'static str> {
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

fn f64_src(ctx: &mut LowerCtx<'_>, inst: &Inst, k: usize) -> Result<SpvId, &'static str> {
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

fn apply_f32_out_mods(ctx: &mut LowerCtx<'_>, omod: u8, clamp: bool, mut f: SpvId) -> SpvId {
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

fn write_f(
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

fn write_i(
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

fn write_u32(ctx: &mut LowerCtx<'_>, inst: &Inst, reg: Reg, x: SpvId, guard: Option<SpvId>) {
    let x = match (sdwa_dst(inst), reg) {
        (Some((sel, unused)), Reg::V(_)) => place_bits(ctx, inst, reg, x, sel, unused),
        _ => x,
    };
    ctx.write_guarded(inst, reg, x, guard);
}

fn write_u64(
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

fn write_f64(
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

fn write_half(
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

fn lane_bits_for(ctx: &mut LowerCtx<'_>, inst: &Inst, r: SpvId) {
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

fn write_carry_out(ctx: &mut LowerCtx<'_>, inst: &Inst, carry: Option<Operand>, bit: SpvId) {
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

fn read_mask_bit(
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

fn read_vcc_bit(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<SpvId, &'static str> {
    let val = inst.read(Reg::S(VCC)).ok_or("v_div_fmas without VCC")?;
    if let Some(&m) = ctx.st.masks.get(&val) {
        return Ok(ctx.eval_bool(m));
    }
    if let Some(&b) = ctx.lane_bits.get(&val) {
        return Ok(b);
    }
    Err("v_div_fmas without VCC")
}

fn scc_in(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<SpvId, &'static str> {
    let v = inst.read(Reg::Scc).ok_or("an unread SCC")?;
    ctx.bool_of(v)
}

fn set_opt(ctx: &mut LowerCtx<'_>, dst: Option<crate::ir::Value>, val: SVal) {
    if let Some(v) = dst {
        ctx.vals.insert(v, val);
    }
}

fn bin_u32(ctx: &mut LowerCtx<'_>, opc: u16, a: SpvId, b: SpvId) -> SpvId {
    let ty = ctx.b.ty_u32();
    ctx.b.emit_res(ctx.cur, opc, ty, &[a, b])
}

fn bin_f32(ctx: &mut LowerCtx<'_>, opc: u16, a: SpvId, b: SpvId) -> SpvId {
    let ty = ctx.b.ty_f32();
    let id = ctx.b.emit_res(ctx.cur, opc, ty, &[a, b]);
    if matches!(opc, op::F_MUL | op::F_ADD | op::F_SUB) {
        ctx.b.decorate(id, dec::NO_CONTRACTION, &[]);
    }
    id
}

fn bin_bool(ctx: &mut LowerCtx<'_>, opc: u16, a: SpvId, b: SpvId) -> SpvId {
    let ty = ctx.b.ty_bool();
    ctx.b.emit_res(ctx.cur, opc, ty, &[a, b])
}

fn not_bool(ctx: &mut LowerCtx<'_>, a: SpvId) -> SpvId {
    let ty = ctx.b.ty_bool();
    ctx.b.emit_res(ctx.cur, op::LOGICAL_NOT, ty, &[a])
}

fn cmp_u32(ctx: &mut LowerCtx<'_>, opc: u16, a: SpvId, b: SpvId) -> SpvId {
    let ty = ctx.b.ty_bool();
    ctx.b.emit_res(ctx.cur, opc, ty, &[a, b])
}

fn cmp_f32(ctx: &mut LowerCtx<'_>, opc: u16, a: SpvId, b: SpvId) -> SpvId {
    let ty = ctx.b.ty_bool();
    ctx.b.emit_res(ctx.cur, opc, ty, &[a, b])
}

fn sel_u32(ctx: &mut LowerCtx<'_>, cond: SpvId, t: SpvId, f: SpvId) -> SpvId {
    let ty = ctx.b.ty_u32();
    ctx.b.emit_res(ctx.cur, op::SELECT, ty, &[cond, t, f])
}

fn sel_f32(ctx: &mut LowerCtx<'_>, cond: SpvId, t: SpvId, f: SpvId) -> SpvId {
    let ty = ctx.b.ty_f32();
    ctx.b.emit_res(ctx.cur, op::SELECT, ty, &[cond, t, f])
}

fn sel_bool(ctx: &mut LowerCtx<'_>, cond: SpvId, t: SpvId, f: SpvId) -> SpvId {
    let ty = ctx.b.ty_bool();
    ctx.b.emit_res(ctx.cur, op::SELECT, ty, &[cond, t, f])
}

fn glsl_f32(ctx: &mut LowerCtx<'_>, ext_op: u32, args: &[SpvId]) -> SpvId {
    let ty = ctx.b.ty_f32();
    ctx.b.emit_glsl(ctx.cur, ext_op, ty, args)
}

fn glsl_u32(ctx: &mut LowerCtx<'_>, ext_op: u32, args: &[SpvId]) -> SpvId {
    let ty = ctx.b.ty_u32();
    ctx.b.emit_glsl(ctx.cur, ext_op, ty, args)
}

fn join64(ctx: &mut LowerCtx<'_>, lo: SpvId, hi: SpvId) -> SpvId {
    ctx.b.require_cap(cap::INT64);
    let u64_ty = ctx.b.ty_u64();
    let lo64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[lo]);
    let hi64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[hi]);
    let k32 = ctx.b.const_u64(32);
    let hi_sh = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u64_ty, &[hi64, k32]);
    ctx.b
        .emit_res(ctx.cur, op::BITWISE_OR, u64_ty, &[lo64, hi_sh])
}

fn split64(ctx: &mut LowerCtx<'_>, x: SpvId) -> (SpvId, SpvId) {
    let u32_ty = ctx.b.ty_u32();
    let u64_ty = ctx.b.ty_u64();
    let k32 = ctx.b.const_u64(32);
    let lo = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u32_ty, &[x]);
    let hi64 = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_RIGHT_LOGICAL, u64_ty, &[x, k32]);
    let hi = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u32_ty, &[hi64]);
    (lo, hi)
}

fn add_sub_carry(
    ctx: &mut LowerCtx<'_>,
    add: bool,
    a: SpvId,
    b: SpvId,
    cin: Option<SpvId>,
) -> (SpvId, SpvId) {
    let opc = if add { op::I_ADD } else { op::I_SUB };
    let mut r = bin_u32(ctx, opc, a, b);
    let mut carry = if add {
        cmp_u32(ctx, op::U_LESS_THAN, r, a)
    } else {
        cmp_u32(ctx, op::U_LESS_THAN, a, b)
    };
    if let Some(cin) = cin {
        let one = ctx.b.const_u32(1);
        let zero = ctx.b.const_u32(0);
        let cin_u = sel_u32(ctx, cin, one, zero);
        let t = r;
        r = bin_u32(ctx, opc, t, cin_u);
        let edge = ctx.b.const_u32(if add { u32::MAX } else { 0 });
        let at_edge = cmp_u32(ctx, op::I_EQUAL, t, edge);
        let more = bin_bool(ctx, op::LOGICAL_AND, cin, at_edge);
        carry = bin_bool(ctx, op::LOGICAL_OR, carry, more);
    }
    (r, carry)
}

fn signed_add_overflow(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId, r: SpvId) -> SpvId {
    let ra = bin_u32(ctx, op::BITWISE_XOR, r, a);
    let rb = bin_u32(ctx, op::BITWISE_XOR, r, b);
    let both = bin_u32(ctx, op::BITWISE_AND, ra, rb);
    let z = ctx.b.const_u32(0);
    cmp_u32(ctx, op::S_LESS_THAN, both, z)
}

fn signed_sub_overflow(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId, r: SpvId) -> SpvId {
    let ab = bin_u32(ctx, op::BITWISE_XOR, a, b);
    let ra = bin_u32(ctx, op::BITWISE_XOR, a, r);
    let both = bin_u32(ctx, op::BITWISE_AND, ab, ra);
    let z = ctx.b.const_u32(0);
    cmp_u32(ctx, op::S_LESS_THAN, both, z)
}

fn mul_hi(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId, signed: bool) -> SpvId {
    let u32_ty = ctx.b.ty_u32();
    let st_ty = ctx.b.ty(TypeKey::Struct {
        fields: vec![u32_ty, u32_ty],
        block: false,
        offsets: Vec::new(),
    });
    let opc = if signed {
        op::S_MUL_EXTENDED
    } else {
        op::U_MUL_EXTENDED
    };
    let pair = ctx.b.emit_res(ctx.cur, opc, st_ty, &[a, b]);
    ctx.b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, u32_ty, &[pair, 1])
}

// RDNA2 firstbit_hi counts from MSB (bit 31 = 0, none = -1), whereas GLSL Find*Msb counts from LSB.
fn first_bit_hi(ctx: &mut LowerCtx<'_>, a: SpvId, signed: bool) -> SpvId {
    let gop = if signed {
        glsl_op::FIND_S_MSB
    } else {
        glsl_op::FIND_U_MSB
    };
    let m = glsl_u32(ctx, gop, &[a]);
    let neg1 = ctx.b.const_u32(u32::MAX);
    let k31 = ctx.b.const_u32(31);
    let is_none = cmp_u32(ctx, op::I_EQUAL, m, neg1);
    let dist = bin_u32(ctx, op::I_SUB, k31, m);
    sel_u32(ctx, is_none, neg1, dist)
}

fn first_bit_hi64(ctx: &mut LowerCtx<'_>, lo: SpvId, hi: SpvId, signed: bool) -> SpvId {
    let neg1 = ctx.b.const_u32(u32::MAX);
    let k32 = ctx.b.const_u32(32);
    if !signed {
        let fh = first_bit_hi(ctx, hi, false);
        let fl = first_bit_hi(ctx, lo, false);
        let hi_none = cmp_u32(ctx, op::I_EQUAL, fh, neg1);
        let lo_none = cmp_u32(ctx, op::I_EQUAL, fl, neg1);
        let fl32 = bin_u32(ctx, op::I_ADD, fl, k32);
        let lo_res = sel_u32(ctx, lo_none, neg1, fl32);
        return sel_u32(ctx, hi_none, lo_res, fh);
    }
    let z = ctx.b.const_u32(0);
    let is_neg = cmp_u32(ctx, op::S_LESS_THAN, hi, z);
    let u32_ty = ctx.b.ty_u32();
    let n_lo = ctx.b.emit_res(ctx.cur, op::NOT, u32_ty, &[lo]);
    let n_hi = ctx.b.emit_res(ctx.cur, op::NOT, u32_ty, &[hi]);
    let t_lo = sel_u32(ctx, is_neg, n_lo, lo);
    let t_hi = sel_u32(ctx, is_neg, n_hi, hi);
    first_bit_hi64(ctx, t_lo, t_hi, false)
}

fn bfe(ctx: &mut LowerCtx<'_>, a: SpvId, off: SpvId, width: SpvId, signed: bool) -> SpvId {
    let k31 = ctx.b.const_u32(31);
    let k32 = ctx.b.const_u32(32);
    let zero = ctx.b.const_u32(0);
    let one = ctx.b.const_u32(1);
    let ones = ctx.b.const_u32(u32::MAX);
    let off = bin_u32(ctx, op::BITWISE_AND, off, k31);
    let shift = if signed {
        op::SHIFT_RIGHT_ARITHMETIC
    } else {
        op::SHIFT_RIGHT_LOGICAL
    };
    let shifted = bin_u32(ctx, shift, a, off);
    let full = cmp_u32(ctx, op::U_GREATER_THAN_EQUAL, width, k32);
    let w = bin_u32(ctx, op::BITWISE_AND, width, k31);
    let mask = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, one, w);
    let mask = bin_u32(ctx, op::I_SUB, mask, one);
    let mask = sel_u32(ctx, full, ones, mask);
    let r = bin_u32(ctx, op::BITWISE_AND, shifted, mask);
    if !signed {
        return r;
    }
    let left = bin_u32(ctx, op::I_SUB, k32, w);
    let left = bin_u32(ctx, op::BITWISE_AND, left, k31);
    let t = bin_u32(ctx, op::SHIFT_LEFT_LOGICAL, r, left);
    let t = bin_u32(ctx, op::SHIFT_RIGHT_ARITHMETIC, t, left);
    let is0 = cmp_u32(ctx, op::I_EQUAL, w, zero);
    let keep = bin_bool(ctx, op::LOGICAL_OR, full, is0);
    sel_u32(ctx, keep, r, t)
}

fn bfe64(ctx: &mut LowerCtx<'_>, a: SpvId, off: SpvId, width: SpvId, signed: bool) -> SpvId {
    let u64_ty = ctx.b.ty_u64();
    let bool_ty = ctx.b.ty_bool();
    let k63_32 = ctx.b.const_u32(63);
    let k64_32 = ctx.b.const_u32(64);
    let zero_32 = ctx.b.const_u32(0);
    let off = bin_u32(ctx, op::BITWISE_AND, off, k63_32);
    let off64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[off]);
    let shift = if signed {
        op::SHIFT_RIGHT_ARITHMETIC
    } else {
        op::SHIFT_RIGHT_LOGICAL
    };
    let shifted = ctx.b.emit_res(ctx.cur, shift, u64_ty, &[a, off64]);
    let full = cmp_u32(ctx, op::U_GREATER_THAN_EQUAL, width, k64_32);
    let w = bin_u32(ctx, op::BITWISE_AND, width, k63_32);
    let w64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[w]);
    let one64 = ctx.b.const_u64(1);
    let ones64 = ctx.b.const_u64(u64::MAX);
    let mask = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u64_ty, &[one64, w64]);
    let mask = ctx.b.emit_res(ctx.cur, op::I_SUB, u64_ty, &[mask, one64]);
    let mask = ctx
        .b
        .emit_res(ctx.cur, op::SELECT, u64_ty, &[full, ones64, mask]);
    let r = ctx
        .b
        .emit_res(ctx.cur, op::BITWISE_AND, u64_ty, &[shifted, mask]);
    if !signed {
        return r;
    }
    let left = bin_u32(ctx, op::I_SUB, k64_32, w);
    let left = bin_u32(ctx, op::BITWISE_AND, left, k63_32);
    let left64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[left]);
    let t = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u64_ty, &[r, left64]);
    let t = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_RIGHT_ARITHMETIC, u64_ty, &[t, left64]);
    let is0 = ctx.b.emit_res(ctx.cur, op::I_EQUAL, bool_ty, &[w, zero_32]);
    let keep = bin_bool(ctx, op::LOGICAL_OR, full, is0);
    ctx.b.emit_res(ctx.cur, op::SELECT, u64_ty, &[keep, r, t])
}

fn bitreplicate_32_to_64(ctx: &mut LowerCtx<'_>, x: SpvId) -> (SpvId, SpvId) {
    let spread16 = |c: &mut LowerCtx<'_>, v: SpvId| {
        let m16 = c.b.const_u32(0xFFFF);
        let mut r = bin_u32(c, op::BITWISE_AND, v, m16);
        for (sh, mask) in [
            (8u32, 0x00FF_00FFu32),
            (4, 0x0F0F_0F0F),
            (2, 0x3333_3333),
            (1, 0x5555_5555),
        ] {
            let ksh = c.b.const_u32(sh);
            let km = c.b.const_u32(mask);
            let s = bin_u32(c, op::SHIFT_LEFT_LOGICAL, r, ksh);
            r = bin_u32(c, op::BITWISE_OR, r, s);
            r = bin_u32(c, op::BITWISE_AND, r, km);
        }
        let k1 = c.b.const_u32(1);
        let dup = bin_u32(c, op::SHIFT_LEFT_LOGICAL, r, k1);
        bin_u32(c, op::BITWISE_OR, r, dup)
    };
    let k16 = ctx.b.const_u32(16);
    let lo = spread16(ctx, x);
    let hi_in = bin_u32(ctx, op::SHIFT_RIGHT_LOGICAL, x, k16);
    let hi = spread16(ctx, hi_in);
    (lo, hi)
}

fn is_nan_f32(ctx: &mut LowerCtx<'_>, f: SpvId) -> SpvId {
    let bits = ctx.as_u32(f);
    let mask = ctx.b.const_u32(0x7FFF_FFFF);
    let abs = bin_u32(ctx, op::BITWISE_AND, bits, mask);
    let inf = ctx.b.const_u32(0x7F80_0000);
    cmp_u32(ctx, op::U_GREATER_THAN, abs, inf)
}

// Preserves RDNA2 -0 < +0 ordering on top of GLSL NMax/NMin.
fn max_min_f32(ctx: &mut LowerCtx<'_>, max: bool, a: SpvId, b: SpvId) -> SpvId {
    let r = glsl_f32(
        ctx,
        if max { glsl_op::N_MAX } else { glsl_op::N_MIN },
        &[a, b],
    );
    let ia = ctx.as_u32(a);
    let ib = ctx.as_u32(b);
    let either = bin_u32(ctx, op::BITWISE_OR, ia, ib);
    let mag = ctx.b.const_u32(0x7FFF_FFFF);
    let either = bin_u32(ctx, op::BITWISE_AND, either, mag);
    let zero = ctx.b.const_u32(0);
    let zeros = cmp_u32(ctx, op::I_EQUAL, either, zero);
    let sign = bin_u32(
        ctx,
        if max { op::BITWISE_AND } else { op::BITWISE_OR },
        ia,
        ib,
    );
    let signed = ctx.as_f32(sign);
    sel_f32(ctx, zeros, signed, r)
}

fn med3_f32(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId, c: SpvId) -> SpvId {
    let lo = glsl_f32(ctx, glsl_op::N_MIN, &[a, b]);
    let hi = glsl_f32(ctx, glsl_op::N_MAX, &[a, b]);
    let t = glsl_f32(ctx, glsl_op::N_MIN, &[hi, c]);
    let median = glsl_f32(ctx, glsl_op::N_MAX, &[lo, t]);
    let least = glsl_f32(ctx, glsl_op::N_MIN, &[lo, c]);
    let nan_a = is_nan_f32(ctx, a);
    let nan_b = is_nan_f32(ctx, b);
    let nan_c = is_nan_f32(ctx, c);
    let nan_ab = bin_bool(ctx, op::LOGICAL_OR, nan_a, nan_b);
    let nan = bin_bool(ctx, op::LOGICAL_OR, nan_ab, nan_c);
    sel_f32(ctx, nan, least, median)
}

fn fract_f32(ctx: &mut LowerCtx<'_>, a: SpvId, threshold: f32, below_one: f32) -> SpvId {
    let r = glsl_f32(ctx, glsl_op::FRACT, &[a]);
    let limit = ctx.b.const_f32(threshold.to_bits());
    let k = ctx.b.const_f32(below_one.to_bits());
    let over = cmp_f32(ctx, op::F_ORD_GREATER_THAN_EQUAL, r, limit);
    sel_f32(ctx, over, k, r)
}

fn trig_turns(ctx: &mut LowerCtx<'_>, x: SpvId, cosine: bool) -> SpvId {
    let zero = ctx.b.const_f32(0);
    let whole = glsl_f32(ctx, glsl_op::ROUND_EVEN, &[x]);
    let part = bin_f32(ctx, op::F_SUB, x, whole);
    let is_zero = cmp_f32(ctx, op::F_ORD_EQUAL, x, zero);
    let part = sel_f32(ctx, is_zero, x, part);
    let k = ctx.b.const_f32(std::f32::consts::TAU.to_bits());
    let angle = bin_f32(ctx, op::F_MUL, part, k);
    let r = glsl_f32(
        ctx,
        if cosine { glsl_op::COS } else { glsl_op::SIN },
        &[angle],
    );
    let at = ctx
        .b
        .const_f32(if cosine { 0.25f32 } else { 0.5f32 }.to_bits());
    let size = glsl_f32(ctx, glsl_op::F_ABS, &[part]);
    let exact = cmp_f32(ctx, op::F_ORD_EQUAL, size, at);
    sel_f32(ctx, exact, zero, r)
}

fn legacy_mul(ctx: &mut LowerCtx<'_>, inst: &Inst, a: SpvId, b: SpvId) -> SpvId {
    if same_fsrc(ctx, inst, 0, 1) {
        return bin_f32(ctx, op::F_MUL, a, a);
    }
    let m = bin_f32(ctx, op::F_MUL, a, b);
    let zero = ctx.b.const_f32(0);
    let az = cmp_f32(ctx, op::F_ORD_EQUAL, a, zero);
    let bz = cmp_f32(ctx, op::F_ORD_EQUAL, b, zero);
    let z = bin_bool(ctx, op::LOGICAL_OR, az, bz);
    sel_f32(ctx, z, zero, m)
}

fn f16_to_f32(ctx: &mut LowerCtx<'_>, h: SpvId) -> SpvId {
    let v2f = ctx.b.ty_vec(ScalarTy::F32, 2);
    let f32_ty = ctx.b.ty_f32();
    let unpacked = ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::UNPACK_HALF2X16, v2f, &[h]);
    ctx.b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[unpacked, 0])
}

pub(super) fn f16_narrow(ctx: &mut LowerCtx<'_>, f: SpvId) -> SpvId {
    let rtz = ctx.mode16 == Some(3);
    f16_bits(ctx, f, rtz)
}

fn f16_bits(ctx: &mut LowerCtx<'_>, f: SpvId, rtz: bool) -> SpvId {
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

fn cvt_norm16_bits(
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

fn cvt_norm16_f32(ctx: &mut LowerCtx<'_>, a: SpvId, signed: bool) -> SpvId {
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

fn clamp_to_16(ctx: &mut LowerCtx<'_>, a: SpvId, signed: bool) -> SpvId {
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

fn f32_to_i32_sat(ctx: &mut LowerCtx<'_>, a: SpvId) -> SpvId {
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

fn f32_to_u32_sat(ctx: &mut LowerCtx<'_>, a: SpvId) -> SpvId {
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

fn f64_to_i32_sat(ctx: &mut LowerCtx<'_>, a: SpvId) -> SpvId {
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

fn f64_to_u32_sat(ctx: &mut LowerCtx<'_>, a: SpvId) -> SpvId {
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
fn f64_to_f32_bits(ctx: &mut LowerCtx<'_>, lo: SpvId, hi: SpvId) -> SpvId {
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

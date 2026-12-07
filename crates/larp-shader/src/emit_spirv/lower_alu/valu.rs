use super::*;

pub(in crate::emit_spirv) fn lower_valu(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, &'static str> {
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

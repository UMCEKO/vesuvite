use super::*;

pub(super) fn lower_valu_int(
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

pub(super) fn lower_valu16(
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

pub(super) fn lower_packed16(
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

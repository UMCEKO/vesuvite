use super::*;

pub(in crate::emit_spirv) fn lower_cvt_pack(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, &'static str> {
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

use super::*;

pub(super) fn lower_valu_f64(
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

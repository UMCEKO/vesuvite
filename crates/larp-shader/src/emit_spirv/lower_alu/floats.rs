use super::*;

pub(super) fn is_nan_f32(ctx: &mut LowerCtx<'_>, f: SpvId) -> SpvId {
    let bits = ctx.as_u32(f);
    let mask = ctx.b.const_u32(0x7FFF_FFFF);
    let abs = bin_u32(ctx, op::BITWISE_AND, bits, mask);
    let inf = ctx.b.const_u32(0x7F80_0000);
    cmp_u32(ctx, op::U_GREATER_THAN, abs, inf)
}

// Preserves RDNA2 -0 < +0 ordering on top of GLSL NMax/NMin.
pub(super) fn max_min_f32(ctx: &mut LowerCtx<'_>, max: bool, a: SpvId, b: SpvId) -> SpvId {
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

pub(super) fn med3_f32(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId, c: SpvId) -> SpvId {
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

pub(super) fn fract_f32(ctx: &mut LowerCtx<'_>, a: SpvId, threshold: f32, below_one: f32) -> SpvId {
    let r = glsl_f32(ctx, glsl_op::FRACT, &[a]);
    let limit = ctx.b.const_f32(threshold.to_bits());
    let k = ctx.b.const_f32(below_one.to_bits());
    let over = cmp_f32(ctx, op::F_ORD_GREATER_THAN_EQUAL, r, limit);
    sel_f32(ctx, over, k, r)
}

pub(super) fn trig_turns(ctx: &mut LowerCtx<'_>, x: SpvId, cosine: bool) -> SpvId {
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

pub(super) fn legacy_mul(ctx: &mut LowerCtx<'_>, inst: &Inst, a: SpvId, b: SpvId) -> SpvId {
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

pub(super) fn f16_to_f32(ctx: &mut LowerCtx<'_>, h: SpvId) -> SpvId {
    let v2f = ctx.b.ty_vec(ScalarTy::F32, 2);
    let f32_ty = ctx.b.ty_f32();
    let unpacked = ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::UNPACK_HALF2X16, v2f, &[h]);
    ctx.b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[unpacked, 0])
}

pub(in crate::emit_spirv) fn f16_narrow(ctx: &mut LowerCtx<'_>, f: SpvId) -> SpvId {
    let rtz = ctx.mode16 == Some(3);
    f16_bits(ctx, f, rtz)
}

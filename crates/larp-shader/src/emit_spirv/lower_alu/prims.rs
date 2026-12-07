use super::*;

pub(super) fn bin_u32(ctx: &mut LowerCtx<'_>, opc: u16, a: SpvId, b: SpvId) -> SpvId {
    let ty = ctx.b.ty_u32();
    ctx.b.emit_res(ctx.cur, opc, ty, &[a, b])
}

pub(super) fn bin_f32(ctx: &mut LowerCtx<'_>, opc: u16, a: SpvId, b: SpvId) -> SpvId {
    let ty = ctx.b.ty_f32();
    let id = ctx.b.emit_res(ctx.cur, opc, ty, &[a, b]);
    if matches!(opc, op::F_MUL | op::F_ADD | op::F_SUB) {
        ctx.b.decorate(id, dec::NO_CONTRACTION, &[]);
    }
    id
}

pub(super) fn bin_bool(ctx: &mut LowerCtx<'_>, opc: u16, a: SpvId, b: SpvId) -> SpvId {
    let ty = ctx.b.ty_bool();
    ctx.b.emit_res(ctx.cur, opc, ty, &[a, b])
}

pub(super) fn not_bool(ctx: &mut LowerCtx<'_>, a: SpvId) -> SpvId {
    let ty = ctx.b.ty_bool();
    ctx.b.emit_res(ctx.cur, op::LOGICAL_NOT, ty, &[a])
}

pub(super) fn cmp_u32(ctx: &mut LowerCtx<'_>, opc: u16, a: SpvId, b: SpvId) -> SpvId {
    let ty = ctx.b.ty_bool();
    ctx.b.emit_res(ctx.cur, opc, ty, &[a, b])
}

pub(super) fn cmp_f32(ctx: &mut LowerCtx<'_>, opc: u16, a: SpvId, b: SpvId) -> SpvId {
    let ty = ctx.b.ty_bool();
    ctx.b.emit_res(ctx.cur, opc, ty, &[a, b])
}

pub(super) fn sel_u32(ctx: &mut LowerCtx<'_>, cond: SpvId, t: SpvId, f: SpvId) -> SpvId {
    let ty = ctx.b.ty_u32();
    ctx.b.emit_res(ctx.cur, op::SELECT, ty, &[cond, t, f])
}

pub(super) fn sel_f32(ctx: &mut LowerCtx<'_>, cond: SpvId, t: SpvId, f: SpvId) -> SpvId {
    let ty = ctx.b.ty_f32();
    ctx.b.emit_res(ctx.cur, op::SELECT, ty, &[cond, t, f])
}

pub(super) fn sel_bool(ctx: &mut LowerCtx<'_>, cond: SpvId, t: SpvId, f: SpvId) -> SpvId {
    let ty = ctx.b.ty_bool();
    ctx.b.emit_res(ctx.cur, op::SELECT, ty, &[cond, t, f])
}

pub(super) fn glsl_f32(ctx: &mut LowerCtx<'_>, ext_op: u32, args: &[SpvId]) -> SpvId {
    let ty = ctx.b.ty_f32();
    ctx.b.emit_glsl(ctx.cur, ext_op, ty, args)
}

pub(super) fn glsl_u32(ctx: &mut LowerCtx<'_>, ext_op: u32, args: &[SpvId]) -> SpvId {
    let ty = ctx.b.ty_u32();
    ctx.b.emit_glsl(ctx.cur, ext_op, ty, args)
}

pub(super) fn join64(ctx: &mut LowerCtx<'_>, lo: SpvId, hi: SpvId) -> SpvId {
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

pub(super) fn split64(ctx: &mut LowerCtx<'_>, x: SpvId) -> (SpvId, SpvId) {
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

pub(super) fn add_sub_carry(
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

pub(super) fn signed_add_overflow(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId, r: SpvId) -> SpvId {
    let ra = bin_u32(ctx, op::BITWISE_XOR, r, a);
    let rb = bin_u32(ctx, op::BITWISE_XOR, r, b);
    let both = bin_u32(ctx, op::BITWISE_AND, ra, rb);
    let z = ctx.b.const_u32(0);
    cmp_u32(ctx, op::S_LESS_THAN, both, z)
}

pub(super) fn signed_sub_overflow(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId, r: SpvId) -> SpvId {
    let ab = bin_u32(ctx, op::BITWISE_XOR, a, b);
    let ra = bin_u32(ctx, op::BITWISE_XOR, a, r);
    let both = bin_u32(ctx, op::BITWISE_AND, ab, ra);
    let z = ctx.b.const_u32(0);
    cmp_u32(ctx, op::S_LESS_THAN, both, z)
}

pub(super) fn mul_hi(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId, signed: bool) -> SpvId {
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
pub(super) fn first_bit_hi(ctx: &mut LowerCtx<'_>, a: SpvId, signed: bool) -> SpvId {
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

pub(super) fn first_bit_hi64(ctx: &mut LowerCtx<'_>, lo: SpvId, hi: SpvId, signed: bool) -> SpvId {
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

pub(super) fn bfe(ctx: &mut LowerCtx<'_>, a: SpvId, off: SpvId, width: SpvId, signed: bool) -> SpvId {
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

pub(super) fn bfe64(ctx: &mut LowerCtx<'_>, a: SpvId, off: SpvId, width: SpvId, signed: bool) -> SpvId {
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

pub(super) fn bitreplicate_32_to_64(ctx: &mut LowerCtx<'_>, x: SpvId) -> (SpvId, SpvId) {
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

use super::*;

pub(super) fn first_lane_mask(ctx: &mut LowerCtx<'_>, active: SpvId) -> (SpvId, SpvId) {
    let c = ctx.cur;
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let uvec4_ty = ctx.b.ty_vec(ScalarTy::U32, 4);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
    let sg = ctx.b.const_u32(scope::SUBGROUP);
    let ballot = ctx
        .b
        .emit_res(c, op::GROUP_NON_UNIFORM_BALLOT, uvec4_ty, &[sg, active]);
    let lo = ctx
        .b
        .emit_res(c, op::COMPOSITE_EXTRACT, u32_ty, &[ballot, 0]);
    let hi = ctx
        .b
        .emit_res(c, op::COMPOSITE_EXTRACT, u32_ty, &[ballot, 1]);
    let c0 = ctx.b.const_u32(0);
    let c32 = ctx.b.const_u32(32);
    let flo = ctx.b.emit_glsl(c, glsl_op::FIND_I_LSB, u32_ty, &[lo]);
    let fhi_raw = ctx.b.emit_glsl(c, glsl_op::FIND_I_LSB, u32_ty, &[hi]);
    let fhi = ctx.b.emit_res(c, op::I_ADD, u32_ty, &[fhi_raw, c32]);
    let in_lo = ctx.b.emit_res(c, op::I_NOT_EQUAL, bool_ty, &[lo, c0]);
    let in_hi = ctx.b.emit_res(c, op::I_NOT_EQUAL, bool_ty, &[hi, c0]);
    let any = ctx.b.emit_res(c, op::LOGICAL_OR, bool_ty, &[in_lo, in_hi]);
    let lane = ctx.b.emit_res(c, op::SELECT, u32_ty, &[in_lo, flo, fhi]);
    let safe_lane = ctx.b.emit_res(c, op::SELECT, u32_ty, &[any, lane, c0]);
    (any, safe_lane)
}

pub(super) fn first_lane(
    ctx: &mut LowerCtx<'_>,
    x: SpvId,
    guard: Option<SpvId>,
    is_ps: bool,
) -> (SpvId, SpvId, Option<SpvId>) {
    let c = ctx.cur;
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
    let sg = ctx.b.const_u32(scope::SUBGROUP);
    let first = ctx
        .b
        .emit_res(c, op::GROUP_NON_UNIFORM_BROADCAST_FIRST, u32_ty, &[sg, x]);
    let helper = if is_ps {
        ctx.b.require_cap(cap::DEMOTE_TO_HELPER_INVOCATION);
        Some(
            ctx.b
                .emit_res(c, op::IS_HELPER_INVOCATION_EXT, bool_ty, &[]),
        )
    } else {
        None
    };
    let active = match (guard, helper) {
        (None, None) => return (first, ctx.b.const_bool(true), None),
        (Some(g), None) => g,
        (None, Some(h)) => ctx.b.emit_res(c, op::LOGICAL_NOT, bool_ty, &[h]),
        (Some(g), Some(h)) => {
            let live = ctx.b.emit_res(c, op::LOGICAL_NOT, bool_ty, &[h]);
            ctx.b.emit_res(c, op::LOGICAL_AND, bool_ty, &[g, live])
        }
    };
    let (any, safe_lane) = first_lane_mask(ctx, active);
    let at_val = ctx.b.emit_res(
        c,
        op::GROUP_NON_UNIFORM_BROADCAST,
        u32_ty,
        &[sg, x, safe_lane],
    );
    let val = ctx.b.emit_res(c, op::SELECT, u32_ty, &[any, at_val, first]);
    (val, any, helper)
}

pub(super) fn quad_read(ctx: &mut LowerCtx<'_>, at: BlockId, x: SpvId, pick: [u32; 4]) -> SpvId {
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM_QUAD);
    let u32_ty = ctx.b.ty_u32();
    let sg = ctx.b.const_u32(scope::SUBGROUP);
    if pick.iter().all(|&q| q == pick[0]) {
        let lane = ctx.b.const_u32(pick[0]);
        return ctx.b.emit_res(
            at,
            op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
            u32_ty,
            &[sg, x, lane],
        );
    }
    let by: [u32; 4] = std::array::from_fn(|p| pick[p] ^ (p as u32));
    let mut across = [None; 4];
    across[0] = Some(x);
    for &d in &by {
        if across[d as usize].is_none() {
            let dir = ctx.b.const_u32(match d {
                1 => 0,
                2 => 1,
                _ => 2,
            });
            across[d as usize] = Some(ctx.b.emit_res(
                at,
                op::GROUP_NON_UNIFORM_QUAD_SWAP,
                u32_ty,
                &[sg, x, dir],
            ));
        }
    }
    let read = |d: u32| across[d as usize].expect("populated above");
    if by.iter().all(|&d| d == by[0]) {
        return read(by[0]);
    }
    let lane = host_lane_id(ctx, at);
    let c3 = ctx.b.const_u32(3);
    let pos = ctx.b.emit_res(at, op::BITWISE_AND, u32_ty, &[lane, c3]);
    let bool_ty = ctx.b.ty_bool();
    let mut r = read(by[0]);
    for p in 1..4u32 {
        if by[p as usize] != by[0] {
            let kp = ctx.b.const_u32(p);
            let is = ctx.b.emit_res(at, op::I_EQUAL, bool_ty, &[pos, kp]);
            r = ctx
                .b
                .emit_res(at, op::SELECT, u32_ty, &[is, read(by[p as usize]), r]);
        }
    }
    r
}

pub(super) fn dpp_write_mask(
    ctx: &mut LowerCtx<'_>,
    at: BlockId,
    row_mask: u8,
    bank_mask: u8,
) -> Option<SpvId> {
    if row_mask == 0xF && bank_mask == 0xF {
        return None;
    }
    let lane = console_lane_in(ctx, at);
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let c4 = ctx.b.const_u32(4);
    let c2 = ctx.b.const_u32(2);
    let c3 = ctx.b.const_u32(3);
    let c1 = ctx.b.const_u32(1);
    let c0 = ctx.b.const_u32(0);
    let ri = ctx
        .b
        .emit_res(at, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[lane, c4]);
    let ri = ctx.b.emit_res(at, op::BITWISE_AND, u32_ty, &[ri, c3]);
    let bi = ctx
        .b
        .emit_res(at, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[lane, c2]);
    let bi = ctx.b.emit_res(at, op::BITWISE_AND, u32_ty, &[bi, c3]);
    let rm = ctx.b.const_u32(u32::from(row_mask));
    let bm = ctx.b.const_u32(u32::from(bank_mask));
    let rb = ctx
        .b
        .emit_res(at, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[rm, ri]);
    let bb = ctx
        .b
        .emit_res(at, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[bm, bi]);
    let both = ctx.b.emit_res(at, op::BITWISE_AND, u32_ty, &[rb, bb]);
    let bit = ctx.b.emit_res(at, op::BITWISE_AND, u32_ty, &[both, c1]);
    Some(ctx.b.emit_res(at, op::I_NOT_EQUAL, bool_ty, &[bit, c0]))
}

pub(super) fn shuffle(ctx: &mut LowerCtx<'_>, at: BlockId, val: SpvId, lane: SpvId) -> SpvId {
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM_SHUFFLE);
    let u32_ty = ctx.b.ty_u32();
    let sg = ctx.b.const_u32(scope::SUBGROUP);
    ctx.b
        .emit_res(at, op::GROUP_NON_UNIFORM_SHUFFLE, u32_ty, &[sg, val, lane])
}

pub(super) fn shuffle_xor(ctx: &mut LowerCtx<'_>, at: BlockId, val: SpvId, mask: SpvId) -> SpvId {
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM_SHUFFLE);
    let u32_ty = ctx.b.ty_u32();
    let sg = ctx.b.const_u32(scope::SUBGROUP);
    ctx.b.emit_res(
        at,
        op::GROUP_NON_UNIFORM_SHUFFLE_XOR,
        u32_ty,
        &[sg, val, mask],
    )
}

pub(super) fn shuffle_relative(
    ctx: &mut LowerCtx<'_>,
    at: BlockId,
    up: bool,
    val: SpvId,
    delta: SpvId,
) -> SpvId {
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM_SHUFFLE_RELATIVE);
    let u32_ty = ctx.b.ty_u32();
    let sg = ctx.b.const_u32(scope::SUBGROUP);
    let opc = if up {
        op::GROUP_NON_UNIFORM_SHUFFLE_UP
    } else {
        op::GROUP_NON_UNIFORM_SHUFFLE_DOWN
    };
    ctx.b.emit_res(at, opc, u32_ty, &[sg, val, delta])
}

pub(super) fn host_lane_id(ctx: &mut LowerCtx<'_>, at: BlockId) -> SpvId {
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    let u32_ty = ctx.b.ty_u32();
    let var = ctx.builtin_var(
        storage::INPUT,
        builtin::SUBGROUP_LOCAL_INVOCATION_ID,
        u32_ty,
    );
    ctx.b.emit_res(at, op::LOAD, u32_ty, &[var])
}

pub(super) fn console_thread_in_entry(ctx: &mut LowerCtx<'_>) -> SpvId {
    let e = ctx.entry;
    if ctx.mesh_info.is_some() {
        if let Some(id) = ctx.flat_tid {
            return id;
        }
        let u32_ty = ctx.b.ty_u32();
        let var = ctx.builtin_var(storage::INPUT, builtin::LOCAL_INVOCATION_INDEX, u32_ty);
        let id = ctx.b.emit_res(e, op::LOAD, u32_ty, &[var]);
        ctx.flat_tid = Some(id);
        return id;
    }
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    let u32_ty = ctx.b.ty_u32();
    let sg_id_var = ctx.builtin_var(storage::INPUT, builtin::SUBGROUP_ID, u32_ty);
    let sg_sz_var = ctx.builtin_var(storage::INPUT, builtin::SUBGROUP_SIZE, u32_ty);
    let sg_id = ctx.b.emit_res(e, op::LOAD, u32_ty, &[sg_id_var]);
    let sg_sz = ctx.b.emit_res(e, op::LOAD, u32_ty, &[sg_sz_var]);
    let lane = host_lane_id(ctx, e);
    let base = ctx.b.emit_res(e, op::I_MUL, u32_ty, &[sg_id, sg_sz]);
    ctx.b.emit_res(e, op::I_ADD, u32_ty, &[base, lane])
}

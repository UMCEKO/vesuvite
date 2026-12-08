use super::*;

pub(in crate::emit_spirv) fn section_independent_of(
    ctx: &LowerCtx<'_>,
    sec: &Section,
    written: &HashSet<Value>,
) -> bool {
    let mask_ok = |mask: Value| {
        if written.contains(&mask) {
            return false;
        }
        ctx.st.masks.get(&mask).is_none_or(|&m| {
            ctx.st
                .bools
                .support(m)
                .into_iter()
                .all(|a| a.values().all(|v| !written.contains(&v)))
        })
    };
    sec.shapes.values().all(|&shape| match shape {
        Shape::K(_) => true,
        Shape::Value(v) => !written.contains(&v),
        Shape::Masked(src, mask, _)
        | Shape::Active(_, src, mask, _)
        | Shape::Prefix(_, src, mask, _, _) => !written.contains(&src) && mask_ok(mask),
        Shape::ActiveF64(lo, hi, mask, _) => {
            !written.contains(&lo) && !written.contains(&hi) && mask_ok(mask)
        }
    })
}

pub(in crate::emit_spirv) fn lower_wave_sections(
    ctx: &mut LowerCtx<'_>,
    secs: &[Section],
) -> Result<bool, &'static str> {
    let mut entries: Vec<(Value, Shape)> = Vec::new();
    for sec in secs {
        let mut part: Vec<(Value, Shape)> = sec.shapes.iter().map(|(&v, &s)| (v, s)).collect();
        part.sort_by_key(|&(v, _)| v.0);
        for (v, shape) in part {
            if !ctx.section_out.is_empty() && !ctx.section_out.contains(&v) {
                continue;
            }
            entries.push((v, shape));
        }
    }
    if entries.is_empty() {
        return Ok(false);
    }
    if !is_split_exchange(ctx) || ctx.exchange_pairs < 2 {
        for (v, shape) in entries {
            let own = ctx.split_facts.own_totals.contains(&v);
            let val = lower_shape(ctx, shape, own)?;
            ctx.write_placed(v, SVal::U32(val));
        }
        return Ok(true);
    }
    enum Pending {
        Reduce {
            dst: Value,
            wave_op: Op,
            ty: SpvId,
            is_float: bool,
            is_signed: bool,
            slot: usize,
        },
        Prefix {
            dst: Value,
            ty: SpvId,
            is_float: bool,
            scan: SpvId,
            slot: usize,
        },
        HalfSum {
            dst: Value,
            slot: usize,
        },
        F64Sum {
            dst: Value,
            high: bool,
            slot_lo: usize,
            slot_hi: usize,
        },
    }
    let mut payload: Vec<SpvId> = Vec::new();
    let mut pending: Vec<Pending> = Vec::new();
    for (v, shape) in entries {
        match shape {
            Shape::K(k) => {
                let c = ctx.b.const_u32(k);
                ctx.write_placed(v, SVal::U32(c));
            }
            Shape::Value(sv) => {
                let val = ctx.u32_of(sv)?;
                ctx.write_placed(v, SVal::U32(val));
            }
            Shape::Masked(src, mask, ident) => {
                let m = *ctx
                    .st
                    .masks
                    .get(&mask)
                    .ok_or("a wave reduction's untracked mask")?;
                let on = ctx.eval_bool(m);
                let x = ctx.u32_of(src)?;
                let id = ctx.b.const_u32(ident);
                let u32_ty = ctx.b.ty_u32();
                let val = ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[on, x, id]);
                ctx.write_placed(v, SVal::U32(val));
            }
            Shape::ActiveF64(lo, hi, mask, high) => {
                let (r_lo, r_hi) = f64_sum_local(ctx, lo, hi, mask)?;
                if !all_lanes(ctx, ctx.cur_ir) {
                    dxil_lower::need(ctx.cur_ir);
                    return Err("a wave reduction where not every lane runs");
                }
                let slot_lo = payload.len();
                payload.push(r_lo);
                let slot_hi = payload.len();
                payload.push(r_hi);
                pending.push(Pending::F64Sum {
                    dst: v,
                    high,
                    slot_lo,
                    slot_hi,
                });
            }
            Shape::Active(wave_op, src, mask, ident) => {
                let (masked, is_half) = prepare_shape_input(ctx, wave_op, src, mask, ident, None)?;
                if is_half {
                    let (mine, halves) = half_sum_local(ctx, masked)?;
                    if halves {
                        let slot = payload.len();
                        payload.push(mine);
                        pending.push(Pending::HalfSum { dst: v, slot });
                    } else {
                        ctx.write_placed(v, SVal::U32(mine));
                    }
                } else if ctx.split_facts.own_totals.contains(&v)
                    && wave_op == Op::Or
                    && !all_lanes(ctx, ctx.cur_ir)
                {
                    let (r, _, _, _) = emit_subgroup_shape(ctx, wave_op, masked, None);
                    ctx.write_placed(v, SVal::U32(r));
                } else {
                    if !all_lanes(ctx, ctx.cur_ir) {
                        dxil_lower::need(ctx.cur_ir);
                        return Err("a wave reduction where not every lane runs");
                    }
                    let (r, ty, is_float, is_signed) = emit_subgroup_shape(ctx, wave_op, masked, None);
                    let rb = if is_float || is_signed {
                        ctx.as_u32(r)
                    } else {
                        r
                    };
                    let slot = payload.len();
                    payload.push(rb);
                    pending.push(Pending::Reduce {
                        dst: v,
                        wave_op,
                        ty,
                        is_float,
                        is_signed,
                        slot,
                    });
                }
            }
            Shape::Prefix(wave_op, src, mask, ident, inclusive) => {
                let (masked, _) =
                    prepare_shape_input(ctx, wave_op, src, mask, ident, Some(inclusive))?;
                if !all_lanes(ctx, ctx.cur_ir) {
                    dxil_lower::need(ctx.cur_ir);
                    return Err("a wave reduction where not every lane runs");
                }
                let (scan, ty, is_float, _) =
                    emit_subgroup_shape(ctx, wave_op, masked, Some(inclusive));
                let (total, _, _, _) = emit_subgroup_shape(ctx, wave_op, masked, None);
                let tb = if is_float { ctx.as_u32(total) } else { total };
                let slot = payload.len();
                payload.push(tb);
                pending.push(Pending::Prefix {
                    dst: v,
                    ty,
                    is_float,
                    scan,
                    slot,
                });
            }
        }
    }
    if payload.is_empty() {
        return Ok(true);
    }
    let mut c = ctx.cur;
    let ex = exchange_halves_batch(ctx, &mut c, &payload);
    for item in pending {
        let res = match item {
            Pending::Reduce {
                dst,
                wave_op,
                ty,
                is_float,
                is_signed,
                slot,
            } => {
                let (lo_u32, hi_u32) = ex[slot];
                let (lo, hi) = if is_float {
                    (ctx.as_f32(lo_u32), ctx.as_f32(hi_u32))
                } else if is_signed {
                    (ctx.as_i32(lo_u32), ctx.as_i32(hi_u32))
                } else {
                    (lo_u32, hi_u32)
                };
                let r = combine_pair(ctx, c, wave_op, ty, lo, hi);
                let out = if is_float || is_signed {
                    ctx.as_u32(r)
                } else {
                    r
                };
                (dst, out)
            }
            Pending::Prefix {
                dst,
                ty,
                is_float,
                scan,
                slot,
            } => {
                let (lo_u32, _) = ex[slot];
                let lo = if is_float { ctx.as_f32(lo_u32) } else { lo_u32 };
                let cl = console_lane_in(ctx, c);
                let c32 = ctx.b.const_u32(32);
                let bool_ty = ctx.b.ty_bool();
                let upper = ctx
                    .b
                    .emit_res(c, op::U_GREATER_THAN_EQUAL, bool_ty, &[cl, c32]);
                let zero = if is_float {
                    ctx.b.const_f32(0)
                } else {
                    ctx.b.const_u32(0)
                };
                let add = ctx.b.emit_res(c, op::SELECT, ty, &[upper, lo, zero]);
                let add_op = if is_float { op::F_ADD } else { op::I_ADD };
                let r = ctx.b.emit_res(c, add_op, ty, &[scan, add]);
                let out = if is_float { ctx.as_u32(r) } else { r };
                (dst, out)
            }
            Pending::HalfSum { dst, slot } => {
                let (lo, hi) = ex[slot];
                (dst, finish_half_sum(ctx, c, lo, hi))
            }
            Pending::F64Sum {
                dst,
                high,
                slot_lo,
                slot_hi,
            } => {
                let (lo0, lo1) = ex[slot_lo];
                let (hi0, hi1) = ex[slot_hi];
                (dst, finish_f64_sum(ctx, c, lo0, lo1, hi0, hi1, high))
            }
        };
        ctx.write_placed(res.0, SVal::U32(res.1));
    }
    Ok(true)
}

pub(in crate::emit_spirv) fn exchange_halves_batch(
    ctx: &mut LowerCtx<'_>,
    at: &mut BlockId,
    mines: &[SpvId],
) -> Vec<(SpvId, SpvId)> {
    if mines.is_empty() {
        return Vec::new();
    }
    let Some((slot, small)) = ctx.exchange.as_ref().map(|&(s, sm, _)| (s, sm)) else {
        let z = ctx.b.const_u32(0);
        return mines.iter().map(|&m| (m, z)).collect();
    };
    if small {
        let z = ctx.b.const_u32(0);
        return mines.iter().map(|&m| (m, z)).collect();
    }
    let per_wave = ctx.exchange_pairs.max(1) as usize;
    let u32_ty = ctx.b.ty_u32();
    let ptr_wg_u32 = ctx.b.ty_ptr(storage::WORKGROUP, u32_ty);
    let pair = exchange_pair(ctx, slot);
    let lds = ctx.lds_var();
    let c5 = ctx.b.const_u32(5);
    let mut out = Vec::with_capacity(mines.len());
    for chunk in mines.chunks(per_wave) {
        let cl = console_lane_in(ctx, *at);
        let half = ctx
            .b
            .emit_res(*at, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[cl, c5]);
        let write_base = ctx.b.emit_res(*at, op::I_ADD, u32_ty, &[pair, half]);
        if !ctx.b.block_is_terminated(*at) {
            let bool_ty = ctx.b.ty_bool();
            let c31 = ctx.b.const_u32(31);
            let c0 = ctx.b.const_u32(0);
            let lane_in_half = ctx.b.emit_res(*at, op::BITWISE_AND, u32_ty, &[cl, c31]);
            let is_writer = ctx
                .b
                .emit_res(*at, op::I_EQUAL, bool_ty, &[lane_in_half, c0]);
            let was_cur = *at == ctx.cur;
            let saved = ctx.cur;
            ctx.cur = *at;
            let (_, merge) = ctx.begin_guarded(is_writer);
            for (i, &mine) in chunk.iter().enumerate() {
                let idx = if i == 0 {
                    write_base
                } else {
                    let off = ctx.b.const_u32((2 * i) as u32);
                    ctx.b.emit_res(ctx.cur, op::I_ADD, u32_ty, &[write_base, off])
                };
                let ptr = ctx
                    .b
                    .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_wg_u32, &[lds, idx]);
                ctx.b.emit(ctx.cur, op::STORE, &[ptr, mine]);
            }
            ctx.end_guarded(merge);
            *at = merge;
            ctx.cur = if was_cur { merge } else { saved };
        } else {
            let wg_scope = ctx.b.const_u32(scope::WORKGROUP);
            let sem = ctx.b.const_u32(0);
            for (i, &mine) in chunk.iter().enumerate() {
                let idx = if i == 0 {
                    write_base
                } else {
                    let off = ctx.b.const_u32((2 * i) as u32);
                    ctx.b.emit_res(*at, op::I_ADD, u32_ty, &[write_base, off])
                };
                let ptr = ctx
                    .b
                    .emit_res(*at, op::ACCESS_CHAIN, ptr_wg_u32, &[lds, idx]);
                ctx.b
                    .emit(*at, op::ATOMIC_STORE, &[ptr, wg_scope, sem, mine]);
            }
        }
        ctx.group_barrier(*at, false);
        for i in 0..chunk.len() {
            let idx0 = if i == 0 {
                pair
            } else {
                let off = ctx.b.const_u32((2 * i) as u32);
                ctx.b.emit_res(*at, op::I_ADD, u32_ty, &[pair, off])
            };
            let off1 = ctx.b.const_u32((2 * i + 1) as u32);
            let idx1 = ctx.b.emit_res(*at, op::I_ADD, u32_ty, &[pair, off1]);
            let p0 = ctx
                .b
                .emit_res(*at, op::ACCESS_CHAIN, ptr_wg_u32, &[lds, idx0]);
            let p1 = ctx
                .b
                .emit_res(*at, op::ACCESS_CHAIN, ptr_wg_u32, &[lds, idx1]);
            let lo = ctx.b.emit_res(*at, op::LOAD, u32_ty, &[p0]);
            let hi = ctx.b.emit_res(*at, op::LOAD, u32_ty, &[p1]);
            out.push((lo, hi));
        }
        ctx.group_barrier(*at, false);
    }
    out
}

pub(in crate::emit_spirv) fn exchange_halves(
    ctx: &mut LowerCtx<'_>,
    at: &mut BlockId,
    mine: SpvId,
) -> (SpvId, SpvId) {
    exchange_halves_batch(ctx, at, &[mine])[0]
}

pub(in crate::emit_spirv) fn lower_wide_branch_cond(
    ctx: &mut LowerCtx<'_>,
    at: BlockId,
    bit: SpvId,
    any: bool,
) -> SpvId {
    if ctx.local && ctx.local_fail.is_none() {
        ctx.local_fail = Some("a wave-wide branch where not every lane runs");
    }
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM_VOTE);
    let bool_ty = ctx.b.ty_bool();
    let sg = ctx.b.const_u32(scope::SUBGROUP);
    if !is_split_exchange(ctx) {
        let opc = if any {
            op::GROUP_NON_UNIFORM_ANY
        } else {
            op::GROUP_NON_UNIFORM_ALL
        };
        return ctx.b.emit_res(at, opc, bool_ty, &[sg, bit]);
    }
    let set = if any {
        bit
    } else {
        ctx.b.emit_res(at, op::LOGICAL_NOT, bool_ty, &[bit])
    };
    let some = ctx
        .b
        .emit_res(at, op::GROUP_NON_UNIFORM_ANY, bool_ty, &[sg, set]);
    let u32_ty = ctx.b.ty_u32();
    let c1 = ctx.b.const_u32(1);
    let c0 = ctx.b.const_u32(0);
    let some_u32 = ctx.b.emit_res(at, op::SELECT, u32_ty, &[some, c1, c0]);
    let mut at = at;
    let (lo, hi) = exchange_halves(ctx, &mut at, some_u32);
    let both = ctx.b.emit_res(at, op::BITWISE_OR, u32_ty, &[lo, hi]);
    let cmp_op = if any { op::I_NOT_EQUAL } else { op::I_EQUAL };
    ctx.b.emit_res(at, cmp_op, bool_ty, &[both, c0])
}

pub(in crate::emit_spirv) fn lower_quad_live(ctx: &mut LowerCtx<'_>, at: BlockId) -> SpvId {
    if ctx.native.stage != HwStage::Ps {
        return ctx.b.const_bool(true);
    }
    ctx.b.require_cap(cap::DEMOTE_TO_HELPER_INVOCATION);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM_QUAD);
    let bool_ty = ctx.b.ty_bool();
    let helper = ctx
        .b
        .emit_res(at, op::IS_HELPER_INVOCATION_EXT, bool_ty, &[]);
    let live = ctx.b.emit_res(at, op::LOGICAL_NOT, bool_ty, &[helper]);
    let sg = ctx.b.const_u32(scope::SUBGROUP);
    let c0 = ctx.b.const_u32(0);
    let mut acc = ctx.b.emit_res(
        at,
        op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
        bool_ty,
        &[sg, live, c0],
    );
    for lane in 1..4u32 {
        let cl = ctx.b.const_u32(lane);
        let q = ctx.b.emit_res(
            at,
            op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
            bool_ty,
            &[sg, live, cl],
        );
        acc = ctx.b.emit_res(at, op::LOGICAL_OR, bool_ty, &[acc, q]);
    }
    acc
}

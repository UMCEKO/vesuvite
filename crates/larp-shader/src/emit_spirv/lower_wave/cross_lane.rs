use super::*;

pub(in crate::emit_spirv) fn lower_cross_lane(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, &'static str> {
    let name = inst.name();
    match &inst.fields {
        Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            gds,
        } => {
            if name == "ds_swizzle_b32" {
                if *gds {
                    return Err("GDS");
                }
                lower_ds_swizzle(ctx, inst, *dst, addr.as_ref(), *offset0, *offset1)?;
                return Ok(true);
            }
            if name == "ds_bpermute_b32" {
                if *gds {
                    return Err("GDS");
                }
                lower_ds_bpermute(ctx, inst, *dst, addr.as_ref(), data, *offset0, *offset1)?;
                return Ok(true);
            }
            Ok(false)
        }
        Fields::Valu(v) => {
            if name == "v_mov_b32"
                && let Some(dpp) = v.dpp
                && v.abs == 0
                && v.neg == 0
                && !v.clamp
                && v.omod == 0
                && v.sdwa.is_none()
            {
                let (val, enable) = lower_dpp(ctx, inst, dpp)?;
                let cur_g = cur_guard(ctx);
                let guard = combine_guard(ctx, cur_g, enable);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a DPP result");
                };
                ctx.write_guarded(inst, Reg::V(reg), val, guard);
                return Ok(true);
            }
            match name {
                "v_permlane16_b32" | "v_permlanex16_b32" => {
                    lower_permlane16(ctx, inst, name == "v_permlanex16_b32")?;
                    Ok(true)
                }
                "v_readfirstlane_b32" => {
                    lower_readfirstlane(ctx, inst)?;
                    Ok(true)
                }
                "v_readlane_b32" => {
                    lower_readlane(ctx, inst)?;
                    Ok(true)
                }
                "v_writelane_b32" => {
                    lower_writelane(ctx, inst)?;
                    Ok(true)
                }
                "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                    lower_mbcnt(ctx, inst, name == "v_mbcnt_hi_u32_b32")?;
                    Ok(true)
                }
                _ => Ok(false),
            }
        }
        _ => Ok(false),
    }
}

pub(in crate::emit_spirv) fn lower_dpp(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    dpp: Dpp,
) -> Result<(SpvId, Option<SpvId>), &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        return Err("a DPP operand");
    };
    let Some(&Operand::Vector { reg, .. }) = v.src.first() else {
        return Err("a DPP operand");
    };
    let x = ctx.u32_of(inst.read(Reg::V(reg)).ok_or("a DPP operand")?)?;
    let c = ctx.cur;
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    if let Dpp::Row {
        ctrl: ctrl @ 0..=0xFF,
        row_mask,
        bank_mask,
        ..
    } = dpp
    {
        let pick: [u32; 4] = std::array::from_fn(|p| (u32::from(ctrl) >> (2 * p)) & 3);
        let r = quad_read(ctx, c, x, pick);
        let enable = dpp_write_mask(ctx, c, row_mask, bank_mask);
        return Ok((r, enable));
    }
    let lane = host_lane_id(ctx, c);
    let c15 = ctx.b.const_u32(15);
    let c_not15 = ctx.b.const_u32(!15);
    let row = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[lane, c_not15]);
    let pos = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[lane, c15]);
    let (mut r, inside, masks, zero) = match dpp {
        Dpp::Lanes { sel, .. } => {
            let c7 = ctx.b.const_u32(7);
            let c_not7 = ctx.b.const_u32(!7);
            let c3 = ctx.b.const_u32(3);
            let p = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[lane, c7]);
            let sh = ctx.b.emit_res(c, op::I_MUL, u32_ty, &[p, c3]);
            let sel_c = ctx.b.const_u32(sel);
            let pick = ctx
                .b
                .emit_res(c, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[sel_c, sh]);
            let pick = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[pick, c7]);
            let base = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[lane, c_not7]);
            let src = ctx.b.emit_res(c, op::BITWISE_OR, u32_ty, &[base, pick]);
            (shuffle(ctx, c, x, src), None, None, false)
        }
        Dpp::Row {
            ctrl,
            row_mask,
            bank_mask,
            bound_ctrl,
            ..
        } => {
            let n = u32::from(ctrl & 15);
            let (val, inside) = match ctrl {
                0x101..=0x10F => {
                    let nn = ctx.b.const_u32(n);
                    let bound = ctx.b.const_u32(16 - n);
                    let ok = ctx.b.emit_res(c, op::U_LESS_THAN, bool_ty, &[pos, bound]);
                    (shuffle_relative(ctx, c, false, x, nn), Some(ok))
                }
                0x111..=0x11F => {
                    let nn = ctx.b.const_u32(n);
                    let ok = ctx
                        .b
                        .emit_res(c, op::U_GREATER_THAN_EQUAL, bool_ty, &[pos, nn]);
                    (shuffle_relative(ctx, c, true, x, nn), Some(ok))
                }
                0x121..=0x12F => {
                    let nn = ctx.b.const_u32(n);
                    let t = ctx.b.emit_res(c, op::I_SUB, u32_ty, &[pos, nn]);
                    let t = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[t, c15]);
                    let src = ctx.b.emit_res(c, op::BITWISE_OR, u32_ty, &[row, t]);
                    (shuffle(ctx, c, x, src), None)
                }
                0x140 | 0x141 => {
                    let m = ctx.b.const_u32(if ctrl == 0x140 { 15 } else { 7 });
                    (shuffle_xor(ctx, c, x, m), None)
                }
                0x150..=0x15F => {
                    let nn = ctx.b.const_u32(n);
                    let src = ctx.b.emit_res(c, op::BITWISE_OR, u32_ty, &[row, nn]);
                    (shuffle(ctx, c, x, src), None)
                }
                0x160..=0x16F => {
                    let nn = ctx.b.const_u32(n);
                    (shuffle_xor(ctx, c, x, nn), None)
                }
                _ => return Err("a DPP lane pattern"),
            };
            let masks = (row_mask != 0xF || bank_mask != 0xF).then_some((row_mask, bank_mask));
            (val, inside, masks, bound_ctrl)
        }
    };
    let mut enable = None;
    if let Some(in_row) = inside {
        if zero {
            let z = ctx.b.const_u32(0);
            r = ctx.b.emit_res(c, op::SELECT, u32_ty, &[in_row, r, z]);
        } else {
            enable = Some(in_row);
        }
    }
    if let Some((rows, banks)) = masks {
        let on = dpp_write_mask(ctx, c, rows, banks);
        enable = combine_guard(ctx, enable, on);
    }
    Ok((r, enable))
}

pub(super) fn lower_ds_swizzle(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    dst: Option<Operand>,
    addr: Option<&Operand>,
    offset0: u8,
    offset1: u8,
) -> Result<(), &'static str> {
    let offset = u32::from(offset0) | (u32::from(offset1) << 8);
    let quad = quad_swizzle(offset);
    let mut x = read_operand(ctx, inst, addr.ok_or("a swizzle source")?)?;
    let guard = cur_guard(ctx);
    let c = ctx.cur;
    let u32_ty = ctx.b.ty_u32();
    if ctx.rules.swizzle_exec
        && let Some(g) = guard
    {
        let z = ctx.b.const_u32(0);
        x = ctx.b.emit_res(c, op::SELECT, u32_ty, &[g, x, z]);
    }
    let r = if quad {
        let pick: [u32; 4] = std::array::from_fn(|p| {
            let p = p as u32;
            if offset & 0x8000 != 0 {
                (offset >> (2 * p)) & 3
            } else {
                let (and, or, xor) = (offset & 3, (offset >> 5) & 3, (offset >> 10) & 3);
                ((p & and) | or) ^ xor
            }
        });
        quad_read(ctx, c, x, pick)
    } else {
        let and_m = (offset & 0x1F) | !0x1F;
        let or_m = (offset >> 5) & 0x1F;
        let xor_m = (offset >> 10) & 0x1F;
        if and_m == u32::MAX && or_m == 0 {
            let xor_c = ctx.b.const_u32(xor_m);
            shuffle_xor(ctx, c, x, xor_c)
        } else {
            let lane = host_lane_id(ctx, c);
            let and_c = ctx.b.const_u32(and_m);
            let or_c = ctx.b.const_u32(or_m);
            let xor_c = ctx.b.const_u32(xor_m);
            let t = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[lane, and_c]);
            let t = ctx.b.emit_res(c, op::BITWISE_OR, u32_ty, &[t, or_c]);
            let src = ctx.b.emit_res(c, op::BITWISE_XOR, u32_ty, &[t, xor_c]);
            shuffle(ctx, c, x, src)
        }
    };
    let Some(Operand::Vector { reg, .. }) = dst else {
        return Err("a swizzle result");
    };
    ctx.write_guarded(inst, Reg::V(reg), r, guard);
    Ok(())
}

pub(super) fn lower_ds_bpermute(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    dst: Option<Operand>,
    addr: Option<&Operand>,
    data: &[Operand],
    offset0: u8,
    offset1: u8,
) -> Result<(), &'static str> {
    let offset = u32::from(offset0) | (u32::from(offset1) << 8);
    let at = read_operand(ctx, inst, addr.ok_or("a permute address")?)?;
    let mut x = read_operand(ctx, inst, data.first().ok_or("a permute source")?)?;
    let guard = cur_guard(ctx);
    let c = ctx.cur;
    let u32_ty = ctx.b.ty_u32();
    let off_c = ctx.b.const_u32(offset);
    let sum = ctx.b.emit_res(c, op::I_ADD, u32_ty, &[at, off_c]);
    let c2 = ctx.b.const_u32(2);
    let c31 = ctx.b.const_u32(31);
    let sh = ctx
        .b
        .emit_res(c, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[sum, c2]);
    let mut src = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[sh, c31]);
    if ctx.wave_size == Some(64) {
        let lane = host_lane_id(ctx, c);
        let c32 = ctx.b.const_u32(32);
        let half = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[lane, c32]);
        src = ctx.b.emit_res(c, op::BITWISE_OR, u32_ty, &[src, half]);
    }
    if let Some(g) = guard {
        let z = ctx.b.const_u32(0);
        x = ctx.b.emit_res(c, op::SELECT, u32_ty, &[g, x, z]);
    }
    let r = shuffle(ctx, c, x, src);
    let Some(Operand::Vector { reg, .. }) = dst else {
        return Err("a permute result");
    };
    ctx.write_guarded(inst, Reg::V(reg), r, guard);
    Ok(())
}

pub(super) fn lower_permlane16(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    cross_row: bool,
) -> Result<(), &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        return Err("a permlane operand");
    };
    let x = read_operand(ctx, inst, v.src.first().ok_or("a permlane source")?)?;
    let s1 = read_operand(ctx, inst, v.src.get(1).ok_or("a permlane selector")?)?;
    let s2 = read_operand(ctx, inst, v.src.get(2).ok_or("a permlane selector")?)?;
    let c = ctx.cur;
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let lane = host_lane_id(ctx, c);
    let c15 = ctx.b.const_u32(15);
    let c8 = ctx.b.const_u32(8);
    let c7 = ctx.b.const_u32(7);
    let c2 = ctx.b.const_u32(2);
    let low = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[lane, c15]);
    let hi_word = ctx
        .b
        .emit_res(c, op::U_GREATER_THAN_EQUAL, bool_ty, &[low, c8]);
    let word = ctx.b.emit_res(c, op::SELECT, u32_ty, &[hi_word, s2, s1]);
    let n = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[low, c7]);
    let sh = ctx.b.emit_res(c, op::SHIFT_LEFT_LOGICAL, u32_ty, &[n, c2]);
    let pick = ctx
        .b
        .emit_res(c, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[word, sh]);
    let pick = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[pick, c15]);
    let row = if cross_row {
        let c_not31 = ctx.b.const_u32(!31);
        let c16 = ctx.b.const_u32(16);
        let half = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[lane, c_not31]);
        let other = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[lane, c16]);
        let other = ctx.b.emit_res(c, op::BITWISE_XOR, u32_ty, &[other, c16]);
        ctx.b.emit_res(c, op::BITWISE_OR, u32_ty, &[half, other])
    } else {
        let c_not15 = ctx.b.const_u32(!15);
        ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[lane, c_not15])
    };
    let from = ctx.b.emit_res(c, op::BITWISE_OR, u32_ty, &[row, pick]);
    let r = shuffle(ctx, c, x, from);
    let Some(Operand::Vector { reg, .. }) = v.dst else {
        return Err("a permlane result");
    };
    let guard = cur_guard(ctx);
    ctx.write_guarded(inst, Reg::V(reg), r, guard);
    Ok(())
}

pub(super) fn lower_readfirstlane(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<(), &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        return Err("a readfirstlane operand");
    };
    let Some(Operand::Scalar { code, .. }) = v.dst else {
        return Err("a readfirstlane result");
    };
    if inst
        .writes
        .first()
        .is_some_and(|w| ctx.res.waterfall.reads.contains(&w.1))
    {
        let a = read_operand(ctx, inst, v.src.first().ok_or("a readfirstlane source")?)?;
        ctx.write(inst, Reg::S(code), SVal::U32(a));
        return Ok(());
    }
    if matches!(v.src.first(), Some(&Operand::Vector { reg, .. })
        if inst.read(Reg::V(reg)).is_some_and(|x| ctx.split_facts.own_alike.contains(&x)))
    {
        let a = read_operand(ctx, inst, v.src.first().ok_or("a readfirstlane source")?)?;
        ctx.write(inst, Reg::S(code), SVal::U32(a));
        return Ok(());
    }
    if ctx
        .split_facts
        .made_of
        .reads
        .contains(&(ctx.cur_ir, ctx.cur_inst))
        && let Some(&Operand::Vector { reg, .. }) = v.src.first()
        && let Some(src_v) = inst.read(Reg::V(reg))
        && let Some(&m) = ctx.made.get(&src_v)
    {
        ctx.made_read_vals.insert(src_v);
        ctx.write(inst, Reg::S(code), SVal::U32(m));
        return Ok(());
    }
    let alike = match v.src.first() {
        Some(&Operand::Vector { reg, .. }) => inst
            .read(Reg::V(reg))
            .is_some_and(|x| ctx.split_facts.uniform.contains(&x)),
        _ => true,
    };
    let is_ps = ctx.native.stage == HwStage::Ps;
    if is_split_exchange(ctx) && !alike && all_lanes(ctx, ctx.cur_ir) && !is_ps && ctx.in_guard == 0
    {
        if let Some(&cached) = ctx.lane_batch.get(&(ctx.cur_ir, ctx.cur_inst)) {
            ctx.write(inst, Reg::S(code), SVal::U32(cached));
            return Ok(());
        }
        let a = read_operand(ctx, inst, v.src.first().ok_or("a readfirstlane source")?)?;
        let my_guard_b = guard_bool(ctx, ctx.cur_ir, ctx.cur_inst);
        let guard = my_guard_b.map(|gb| ctx.eval_bool(gb));
        let per_wave = ctx.exchange_pairs.max(1) as usize;
        let max_batch = if guard.is_some() {
            per_wave.saturating_sub(1).max(1)
        } else {
            per_wave
        };
        let mut batch: Vec<(usize, SpvId)> = vec![(ctx.cur_inst, a)];
        if max_batch > 1 {
            let cur_ir = ctx.cur_ir;
            let insts = &ctx.p.blocks[cur_ir].insts;
            let len = insts.len();
            for j in (ctx.cur_inst + 1)..len {
                if batch.len() >= max_batch || is_in_section(ctx, cur_ir, j) {
                    break;
                }
                let q = &insts[j];
                if blocks_lookahead(q, true) {
                    break;
                }
                if q.name() != "v_readfirstlane_b32"
                    || q.writes
                        .first()
                        .is_some_and(|w| ctx.res.waterfall.reads.contains(&w.1))
                    || ctx.lane_batch.contains_key(&(cur_ir, j))
                    || readfirstlane_elided(ctx, cur_ir, j, q)
                {
                    continue;
                }
                if guard_bool(ctx, cur_ir, j) != my_guard_b {
                    break;
                }
                if let Fields::Valu(vq) = &q.fields
                    && let Some(src_op) = vq.src.first()
                    && let Some(xq) = try_existing_operand(ctx, q, src_op)
                {
                    batch.push((j, xq));
                }
            }
        }
        ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
        ctx.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
        let u32_ty = ctx.b.ty_u32();
        let sg = ctx.b.const_u32(scope::SUBGROUP);
        let cur_ir = ctx.cur_ir;
        if let Some(g) = guard {
            let bool_ty = ctx.b.ty_bool();
            let c1 = ctx.b.const_u32(1);
            let c0 = ctx.b.const_u32(0);
            let (any, safe_lane) = first_lane_mask(ctx, g);
            let c = ctx.cur;
            let has = ctx.b.emit_res(c, op::SELECT, u32_ty, &[any, c1, c0]);
            let mut payload = Vec::with_capacity(1 + batch.len());
            payload.push(has);
            for &(_, x) in &batch {
                let first =
                    ctx.b
                        .emit_res(c, op::GROUP_NON_UNIFORM_BROADCAST_FIRST, u32_ty, &[sg, x]);
                let at_val = ctx.b.emit_res(
                    c,
                    op::GROUP_NON_UNIFORM_BROADCAST,
                    u32_ty,
                    &[sg, x, safe_lane],
                );
                let mine = ctx.b.emit_res(c, op::SELECT, u32_ty, &[any, at_val, first]);
                payload.push(mine);
            }
            let mut c = ctx.cur;
            let ex = exchange_halves_batch(ctx, &mut c, &payload);
            let (lo_has, hi_has) = ex[0];
            let in_lo = ctx.b.emit_res(c, op::I_NOT_EQUAL, bool_ty, &[lo_has, c0]);
            let in_hi = ctx.b.emit_res(c, op::I_NOT_EQUAL, bool_ty, &[hi_has, c0]);
            let mut first_res = c0;
            for (k, &(idx, _)) in batch.iter().enumerate() {
                let (lo, hi) = ex[k + 1];
                let hi_or_lo = ctx.b.emit_res(c, op::SELECT, u32_ty, &[in_hi, hi, lo]);
                let res = ctx
                    .b
                    .emit_res(c, op::SELECT, u32_ty, &[in_lo, lo, hi_or_lo]);
                if k == 0 {
                    first_res = res;
                } else {
                    ctx.lane_batch.insert((cur_ir, idx), res);
                }
            }
            ctx.write(inst, Reg::S(code), SVal::U32(first_res));
            return Ok(());
        }
        let c = ctx.cur;
        let mines: Vec<SpvId> = batch
            .iter()
            .map(|&(_, x)| {
                ctx.b
                    .emit_res(c, op::GROUP_NON_UNIFORM_BROADCAST_FIRST, u32_ty, &[sg, x])
            })
            .collect();
        let mut c = ctx.cur;
        let ex = exchange_halves_batch(ctx, &mut c, &mines);
        for (k, &(idx, _)) in batch.iter().enumerate().skip(1) {
            ctx.lane_batch.insert((cur_ir, idx), ex[k].0);
        }
        ctx.write(inst, Reg::S(code), SVal::U32(ex[0].0));
        return Ok(());
    }
    let a = read_operand(ctx, inst, v.src.first().ok_or("a readfirstlane source")?)?;
    let guard = cur_guard(ctx);
    let (mine, any, helper) = first_lane(ctx, a, guard, is_ps);
    let mut r = if is_split_exchange(ctx) && !alike && all_lanes(ctx, ctx.cur_ir) {
        let mut c = ctx.cur;
        if guard.is_none() {
            let (lo, _) = exchange_halves(ctx, &mut c, mine);
            lo
        } else {
            let u32_ty = ctx.b.ty_u32();
            let bool_ty = ctx.b.ty_bool();
            let c1 = ctx.b.const_u32(1);
            let c0 = ctx.b.const_u32(0);
            let has = ctx.b.emit_res(c, op::SELECT, u32_ty, &[any, c1, c0]);
            let ex = exchange_halves_batch(ctx, &mut c, &[has, mine]);
            let ((lo_has, hi_has), (lo, hi)) = (ex[0], ex[1]);
            let in_lo = ctx.b.emit_res(c, op::I_NOT_EQUAL, bool_ty, &[lo_has, c0]);
            let in_hi = ctx.b.emit_res(c, op::I_NOT_EQUAL, bool_ty, &[hi_has, c0]);
            let hi_or_lo = ctx.b.emit_res(c, op::SELECT, u32_ty, &[in_hi, hi, lo]);
            ctx.b
                .emit_res(c, op::SELECT, u32_ty, &[in_lo, lo, hi_or_lo])
        }
    } else {
        mine
    };
    if let Some(h) = helper {
        // Helper invocations take their own value so PS waterfall loops terminate immediately.
        let u32_ty = ctx.b.ty_u32();
        r = ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[h, a, r]);
    }
    ctx.write(inst, Reg::S(code), SVal::U32(r));
    Ok(())
}

pub(super) fn lower_readlane(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<(), &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        return Err("a readlane operand");
    };
    let Some(Operand::Scalar { code, .. }) = v.dst else {
        return Err("a readlane result");
    };
    if ctx.local && !ctx.local_any {
        return Err("a lane read in a half-wave");
    }
    if is_split_exchange(ctx) && !ctx.local {
        if !all_lanes(ctx, ctx.cur_ir) {
            dxil_lower::need(ctx.cur_ir);
            return Err("a lane read where not every lane runs");
        }
        if let Some(&cached) = ctx.lane_batch.get(&(ctx.cur_ir, ctx.cur_inst)) {
            ctx.write(inst, Reg::S(code), SVal::U32(cached));
            return Ok(());
        }
        let a = read_operand(ctx, inst, v.src.first().ok_or("a readlane source")?)?;
        let lane_op = v.src.get(1).ok_or("a readlane lane")?;
        let lane = read_operand(ctx, inst, lane_op)?;
        let slot = ctx.exchange.as_ref().expect("split exchange").0;
        let max_slots = (2 * ctx.exchange_pairs.max(1)) as usize;
        let cur_ir = ctx.cur_ir;
        let mut batch: Vec<(usize, SpvId, SpvId)> = vec![(ctx.cur_inst, a, lane)];
        if ctx.in_guard == 0 && max_slots > 1 {
            let insts = &ctx.p.blocks[cur_ir].insts;
            let len = insts.len();
            for j in (ctx.cur_inst + 1)..len {
                if batch.len() >= max_slots || is_in_section(ctx, cur_ir, j) {
                    break;
                }
                let q = &insts[j];
                if blocks_lookahead(q, false) {
                    break;
                }
                if q.name() != "v_readlane_b32" || ctx.lane_batch.contains_key(&(cur_ir, j)) {
                    continue;
                }
                if let Fields::Valu(vq) = &q.fields
                    && let (Some(xop), Some(lop)) = (vq.src.first(), vq.src.get(1))
                    && let (Some(xq), Some(lq)) = (
                        try_existing_operand(ctx, q, xop),
                        try_existing_operand(ctx, q, lop),
                    )
                {
                    batch.push((j, xq, lq));
                }
            }
        }
        let cl = console_lane_in(ctx, ctx.cur);
        let bool_ty = ctx.b.ty_bool();
        let u32_ty = ctx.b.ty_u32();
        let ptr_wg_u32 = ctx.b.ty_ptr(storage::WORKGROUP, u32_ty);
        let base = exchange_pair(ctx, slot);
        let lds = ctx.lds_var();
        let mut lanes_order: Vec<SpvId> = Vec::new();
        for &(_, _, lk) in &batch {
            if !lanes_order.contains(&lk) {
                lanes_order.push(lk);
            }
        }
        for target_lane in lanes_order {
            let is = ctx
                .b
                .emit_res(ctx.cur, op::I_EQUAL, bool_ty, &[cl, target_lane]);
            let (_, merge) = ctx.begin_guarded(is);
            for (k, &(_, xk, lk)) in batch.iter().enumerate() {
                if lk == target_lane {
                    let idx = if k == 0 {
                        base
                    } else {
                        let off = ctx.b.const_u32(k as u32);
                        ctx.b.emit_res(ctx.cur, op::I_ADD, u32_ty, &[base, off])
                    };
                    let store_ptr = ctx
                        .b
                        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_wg_u32, &[lds, idx]);
                    ctx.b.emit(ctx.cur, op::STORE, &[store_ptr, xk]);
                }
            }
            ctx.end_guarded(merge);
        }
        let c2 = ctx.cur;
        ctx.group_barrier(c2, false);
        let mut first_val = a;
        for (k, &(inst_idx, _, _)) in batch.iter().enumerate() {
            let idx = if k == 0 {
                base
            } else {
                let off = ctx.b.const_u32(k as u32);
                ctx.b.emit_res(c2, op::I_ADD, u32_ty, &[base, off])
            };
            let load_ptr = ctx
                .b
                .emit_res(c2, op::ACCESS_CHAIN, ptr_wg_u32, &[lds, idx]);
            let val = ctx.b.emit_res(c2, op::LOAD, u32_ty, &[load_ptr]);
            if k == 0 {
                first_val = val;
            } else {
                ctx.lane_batch.insert((cur_ir, inst_idx), val);
            }
        }
        ctx.group_barrier(c2, false);
        ctx.write(inst, Reg::S(code), SVal::U32(first_val));
        return Ok(());
    }
    let a = read_operand(ctx, inst, v.src.first().ok_or("a readlane source")?)?;
    let lane_op = v.src.get(1).ok_or("a readlane lane")?;
    let lane = read_operand(ctx, inst, lane_op)?;
    let r = if ctx.local {
        let u32_ty = ctx.b.ty_u32();
        let c31 = ctx.b.const_u32(31);
        let here = ctx.b.emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[lane, c31]);
        shuffle(ctx, ctx.cur, a, here)
    } else if matches!(lane_op, Operand::Const(_) | Operand::Literal(_)) {
        ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
        ctx.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
        let u32_ty = ctx.b.ty_u32();
        let sg = ctx.b.const_u32(scope::SUBGROUP);
        ctx.b.emit_res(
            ctx.cur,
            op::GROUP_NON_UNIFORM_BROADCAST,
            u32_ty,
            &[sg, a, lane],
        )
    } else {
        shuffle(ctx, ctx.cur, a, lane)
    };
    ctx.write(inst, Reg::S(code), SVal::U32(r));
    Ok(())
}

pub(super) fn lower_writelane(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<(), &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        return Err("a writelane operand");
    };
    let a = read_operand(ctx, inst, v.src.first().ok_or("a writelane source")?)?;
    let lane = read_operand(ctx, inst, v.src.get(1).ok_or("a writelane lane")?)?;
    let Some(Operand::Vector { reg, .. }) = v.dst else {
        return Err("a lane write");
    };
    let old = match inst.read(Reg::V(reg)) {
        Some(o) => ctx.u32_of(o)?,
        None => ctx.b.const_u32(0),
    };
    if ctx.local && !ctx.local_any {
        return Err("a lane write in a half-wave");
    }
    let c = ctx.cur;
    let me = console_lane_in(ctx, c);
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let is = ctx.b.emit_res(c, op::I_EQUAL, bool_ty, &[me, lane]);
    let r = ctx.b.emit_res(c, op::SELECT, u32_ty, &[is, a, old]);
    ctx.write(inst, Reg::V(reg), SVal::U32(r));
    Ok(())
}

pub(super) fn lower_mbcnt(ctx: &mut LowerCtx<'_>, inst: &Inst, high: bool) -> Result<(), &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        return Err("an mbcnt operand");
    };
    let mask_op = v.src.first().ok_or("an mbcnt mask")?;
    let a = read_operand(ctx, inst, mask_op)?;
    let b = read_operand(ctx, inst, v.src.get(1).ok_or("an mbcnt addend")?)?;
    let c = ctx.cur;
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let lane = console_lane_in(ctx, c);
    let c32 = ctx.b.const_u32(32);
    let below = if high {
        let z = ctx.b.const_u32(0);
        let sub = ctx.b.emit_res(c, op::I_SUB, u32_ty, &[lane, c32]);
        let is_lo = ctx.b.emit_res(c, op::U_LESS_THAN, bool_ty, &[lane, c32]);
        ctx.b.emit_res(c, op::SELECT, u32_ty, &[is_lo, z, sub])
    } else {
        lane
    };
    let c1 = ctx.b.const_u32(1);
    let c31 = ctx.b.const_u32(31);
    let ones = ctx.b.const_u32(u32::MAX);
    let sh = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[below, c31]);
    let bit = ctx.b.emit_res(c, op::SHIFT_LEFT_LOGICAL, u32_ty, &[c1, sh]);
    let lo_mask = ctx.b.emit_res(c, op::I_SUB, u32_ty, &[bit, c1]);
    let full = ctx
        .b
        .emit_res(c, op::U_GREATER_THAN_EQUAL, bool_ty, &[below, c32]);
    let m = ctx
        .b
        .emit_res(c, op::SELECT, u32_ty, &[full, ones, lo_mask]);
    let x = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[a, m]);
    let n = ctx.b.emit_res(c, op::BIT_COUNT, u32_ty, &[x]);
    let res = ctx.b.emit_res(c, op::I_ADD, u32_ty, &[n, b]);
    let Some(Operand::Vector { reg, .. }) = v.dst else {
        return Err("an mbcnt result");
    };
    let guard = cur_guard(ctx);
    ctx.write_guarded(inst, Reg::V(reg), res, guard);
    Ok(())
}

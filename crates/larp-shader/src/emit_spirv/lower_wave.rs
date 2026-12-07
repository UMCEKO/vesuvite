use std::collections::HashSet;

use crate::emit::wave::{Op, Section, Shape};
use crate::emit::{by_hash, lower as dxil_lower, sites};
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::ir::{EXEC, Inst, Reg, Value};
use crate::native::{HwStage, StageIo};
use crate::structure::{Atom, Bool, LaneExit, Structured};

use super::LowerCtx;
use super::types::{
    BlockId, SVal, ScalarTy, SpvId, builtin, cap, glsl_op, group_op, op, scope, storage,
};

const EXCHANGE_BATCH_MAX: u32 = 16;
const MAX_LDS_DWORDS: u32 = 8192;

#[derive(Clone, Default)]
pub(crate) struct SplitFacts {
    pub(crate) uniform: HashSet<Value>,
    pub(crate) own_alike: HashSet<Value>,
    pub(crate) own_totals: HashSet<Value>,
    pub(crate) made_of: dxil_lower::Made,
    pub(crate) lds_left: dxil_lower::LdsLeft,
}

#[derive(Clone)]
#[allow(dead_code)]
pub(super) struct WavePlan {
    pub wave64: bool,
    pub split_wave64: bool,
    pub split_lds: bool,
    pub lds_meet: Option<(Vec<bool>, Vec<dxil_lower::Meetings>)>,
    pub flat_group: bool,
    pub host_threads: [u32; 3],
    pub required_subgroup_size: Option<u32>,
    pub lds_exchange_bytes: u32,
    pub exchange_pairs: u32,
    pub all_lanes: Vec<bool>,
    pub split_facts: SplitFacts,
}

pub(super) fn plan_wave(ctx: &LowerCtx<'_>) -> WavePlan {
    let wave64 = ctx.native.wave64;
    let non_waterfall_readfirstlane = |i: &Inst| {
        i.name() == "v_readfirstlane_b32"
            && i.writes
                .first()
                .is_some_and(|w| !ctx.res.waterfall.reads.contains(&w.1))
    };
    match &ctx.native.io {
        StageIo::Ms(ms) => WavePlan {
            wave64,
            split_wave64: false,
            split_lds: false,
            lds_meet: None,
            flat_group: false,
            host_threads: [ms.threads, 1, 1],
            required_subgroup_size: None,
            lds_exchange_bytes: 0,
            exchange_pairs: 0,
            all_lanes: Vec::new(),
            split_facts: SplitFacts::default(),
        },
        StageIo::Cs(cs) => {
            let t = cs.threads;
            let group = t.iter().product::<u32>();
            let lowering = by_hash::current_lowering();
            let mut lds_dwords = cs.lds_bytes() / 4;
            if let Some(own) = lowering.own_barriers {
                lds_dwords = lds_dwords.min(own);
            }
            let insts = || ctx.p.blocks.iter().flat_map(|b| &b.insts);
            let console_lanes = insts().any(|i| {
                let n = i.name();
                implicit_derivatives(n)
                    || n.starts_with("ds_swizzle")
                    || n.contains("permute")
                    || n.starts_with("v_mbcnt")
                    || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                    || non_waterfall_readfirstlane(i)
                    || matches!(&i.fields, Fields::Valu(v) if v.dpp.is_some())
                    || reads_mask_as_data(ctx.st, i)
            }) || lane_constant_masks(ctx.st)
                || !ctx.st.wide.is_empty();
            let mut wave = if wave64 { 64 } else { 32 };
            let one_wave = group <= wave;
            let mut split_wave64 = false;
            let mut split_lds = false;
            let mut lds_meet: Option<(Vec<bool>, Vec<dxil_lower::Meetings>)> = None;
            let mut exchange_dwords = 0u32;
            let mut exchange_pairs = 0u32;
            let mut all_lanes = vec![true; ctx.p.blocks.len()];
            let mut split_facts = SplitFacts::default();
            if wave == 64
                && crate::emit::host_uses_wave32()
                && (console_lanes || one_wave && lds_dwords > 0)
            {
                if dxil_lower::local_waves() {
                    wave = 32;
                } else {
                    let crosses = insts().any(|i| {
                        let n = i.name();
                        n.starts_with("v_mbcnt")
                            || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                            || n.starts_with("ds_permute")
                            || non_waterfall_readfirstlane(i)
                            || reads_mask_as_data(ctx.st, i)
                    }) || lane_constant_masks(ctx.st)
                        || !ctx.st.wide.is_empty();
                    if !crosses && (lds_dwords == 0 || group <= 32) {
                        wave = 32;
                    } else {
                        let every = if lowering.alike {
                            crate::emit::alike::find(ctx.p, ctx.st, &ctx.res.waterfall.reads)
                                .map(|a| a.all)
                        } else {
                            dxil_lower::all_lane_blocks(ctx.st)
                        };
                        if let Some(all) = every {
                            let lds = |i: &Inst| {
                                matches!(i.fields, Fields::Ds { .. })
                                    && !(i.name().starts_with("ds_swizzle")
                                        || i.name().contains("permute"))
                            };
                            let within = |blocks: &[bool]| {
                                ctx.p.blocks.iter().enumerate().all(|(b, blk)| {
                                    blk.insts.iter().all(|inst| {
                                        !lds(inst) || blocks.get(b).copied().unwrap_or(false)
                                    })
                                })
                            };
                            let split = lds_dwords > 0 && group > 32;
                            let own_barriers = lowering.own_barriers.is_some();
                            let mut lds_ok = !split || own_barriers || within(&all);
                            let tests = dxil_lower::own_loop_tests(ctx.st).unwrap_or_default();
                            let once: Vec<bool> = all
                                .iter()
                                .enumerate()
                                .map(|(b, &a)| a && !tests.get(b).copied().unwrap_or(false))
                                .collect();
                            if split && !own_barriers && !within(&once) {
                                let lane = dxil_lower::half_lane(ctx.p, ctx.native);
                                if let Some(meet) = dxil_lower::lds_meetings(ctx.p, ctx.st, &once, lane) {
                                    lds_meet = Some((once, meet));
                                    lds_ok = true;
                                } else if !lds_ok
                                    && let Some(meet) = dxil_lower::lds_meetings(ctx.p, ctx.st, &all, lane)
                                {
                                    lds_meet = Some((all.clone(), meet));
                                    lds_ok = true;
                                }
                            }
                            if !lds_ok && !own_barriers {
                                for (b, blk) in ctx.p.blocks.iter().enumerate() {
                                    if !all.get(b).copied().unwrap_or(false) && blk.insts.iter().any(lds) {
                                        dxil_lower::need(b);
                                    }
                                }
                            }
                            if lds_ok {
                                wave = 32;
                                split_wave64 = true;
                                split_lds = split && !own_barriers;
                                all_lanes = all;
                                if split_lds {
                                    let (blocks, meet) = match &lds_meet {
                                        Some((blocks, meet)) => (&blocks[..], Some(&meet[..])),
                                        None => (&all_lanes[..], None),
                                    };
                                    split_facts.lds_left =
                                        dxil_lower::lds_left_out(ctx.p, ctx.st, blocks, meet);
                                }
                                if crosses {
                                    let console_waves = group.div_ceil(64).max(1);
                                    let avail = MAX_LDS_DWORDS.saturating_sub(ctx.lds_dwords);
                                    let pairs = if group > 32 {
                                        (avail / (2 * console_waves)).clamp(1, EXCHANGE_BATCH_MAX)
                                    } else {
                                        1
                                    };
                                    exchange_dwords += 2 * pairs * console_waves;
                                    exchange_pairs = pairs;
                                    if group > 32 {
                                        split_facts.uniform =
                                            dxil_lower::lane_uniform(ctx.p, ctx.st, &all_lanes);
                                        let own_bits = crate::emit::own_bits::find(ctx.p, ctx.st);
                                        let mut per_lane = ctx.res.waterfall.reads.clone();
                                        per_lane.extend(
                                            own_bits.totals.iter().chain(&own_bits.alike).copied(),
                                        );
                                        let made = dxil_lower::scalar_made(
                                            ctx.p,
                                            ctx.st,
                                            &all_lanes,
                                            &per_lane,
                                        );
                                        split_facts.own_alike = own_bits.alike;
                                        split_facts.own_totals = own_bits.totals;
                                        split_facts.made_of = prune_made(ctx.p, made);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let required_subgroup_size =
                (console_lanes || one_wave && lds_dwords > 0).then_some(wave);
            let flat_group =
                required_subgroup_size.is_some_and(|w| w != 0 && t[0] % w != 0 && group % w == 0);
            let host_threads = if flat_group { [group, 1, 1] } else { t };
            WavePlan {
                wave64,
                split_wave64,
                split_lds,
                lds_meet,
                flat_group,
                host_threads,
                required_subgroup_size,
                lds_exchange_bytes: exchange_dwords * 4,
                exchange_pairs,
                all_lanes,
                split_facts,
            }
        }
        _ => WavePlan {
            wave64,
            split_wave64: false,
            split_lds: false,
            lds_meet: None,
            flat_group: false,
            host_threads: [0, 0, 0],
            required_subgroup_size: None,
            lds_exchange_bytes: 0,
            exchange_pairs: 0,
            all_lanes: Vec::new(),
            split_facts: SplitFacts::default(),
        },
    }
}

pub(super) fn lower_cross_lane(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, &'static str> {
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

pub(super) fn lower_dpp(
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

pub(super) fn section_independent_of(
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

pub(super) fn lower_wave_sections(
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

pub(super) fn exchange_halves_batch(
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

pub(super) fn exchange_halves(
    ctx: &mut LowerCtx<'_>,
    at: &mut BlockId,
    mine: SpvId,
) -> (SpvId, SpvId) {
    exchange_halves_batch(ctx, at, &[mine])[0]
}

pub(super) fn lower_wide_branch_cond(
    ctx: &mut LowerCtx<'_>,
    at: BlockId,
    bit: SpvId,
    any: bool,
) -> SpvId {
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

pub(super) fn lower_quad_live(ctx: &mut LowerCtx<'_>, at: BlockId) -> SpvId {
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

fn lower_ds_swizzle(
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

fn lower_ds_bpermute(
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

fn lower_permlane16(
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

fn lower_readfirstlane(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<(), &'static str> {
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

fn lower_readlane(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<(), &'static str> {
    let Fields::Valu(v) = &inst.fields else {
        return Err("a readlane operand");
    };
    let Some(Operand::Scalar { code, .. }) = v.dst else {
        return Err("a readlane result");
    };
    if is_split_exchange(ctx) {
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
    let r = if matches!(lane_op, Operand::Const(_) | Operand::Literal(_)) {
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

fn lower_writelane(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<(), &'static str> {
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
    let c = ctx.cur;
    let me = console_lane_in(ctx, c);
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let is = ctx.b.emit_res(c, op::I_EQUAL, bool_ty, &[me, lane]);
    let r = ctx.b.emit_res(c, op::SELECT, u32_ty, &[is, a, old]);
    ctx.write(inst, Reg::V(reg), SVal::U32(r));
    Ok(())
}

fn lower_mbcnt(ctx: &mut LowerCtx<'_>, inst: &Inst, high: bool) -> Result<(), &'static str> {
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

fn prepare_shape_input(
    ctx: &mut LowerCtx<'_>,
    wave_op: Op,
    src: Value,
    mask: Value,
    ident: u32,
    prefix: Option<bool>,
) -> Result<(SpvId, bool), &'static str> {
    if ctx.mesh_info.is_some()
        && (prefix.is_some()
            || !matches!(
                wave_op,
                Op::MinU | Op::MaxU | Op::MinI | Op::MaxI | Op::MinF | Op::MaxF
            ))
    {
        return Err("a wave reduction in a mesh shader");
    }
    let m = *ctx
        .st
        .masks
        .get(&mask)
        .ok_or("a wave reduction's untracked mask")?;
    let on = ctx.eval_bool(m);
    let x = ctx.u32_of(src)?;
    let id = ctx.b.const_u32(ident);
    let u32_ty = ctx.b.ty_u32();
    let masked = ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[on, x, id]);
    if wave_op == Op::AddH {
        if prefix.is_some() {
            return Err("a wave prefix of an operation other than a sum");
        }
        return Ok((masked, true));
    }
    if prefix.is_some() && !matches!(wave_op, Op::AddU | Op::AddF) {
        return Err("a wave prefix of an operation other than a sum");
    }
    Ok((masked, false))
}

fn emit_subgroup_shape(
    ctx: &mut LowerCtx<'_>,
    wave_op: Op,
    masked: SpvId,
    prefix: Option<bool>,
) -> (SpvId, SpvId, bool, bool) {
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM_ARITHMETIC);
    let u32_ty = ctx.b.ty_u32();
    let c = ctx.cur;
    let sg = ctx.b.const_u32(scope::SUBGROUP);
    let gop = match prefix {
        None => group_op::REDUCE,
        Some(true) => group_op::INCLUSIVE_SCAN,
        Some(false) => group_op::EXCLUSIVE_SCAN,
    };
    let is_float = matches!(wave_op, Op::AddF | Op::MinF | Op::MaxF);
    let is_signed = matches!(wave_op, Op::MinI | Op::MaxI);
    let (spv_op, ty, arg) = match wave_op {
        Op::AddU => (op::GROUP_NON_UNIFORM_I_ADD, u32_ty, masked),
        Op::AddF => (
            op::GROUP_NON_UNIFORM_F_ADD,
            ctx.b.ty_f32(),
            ctx.as_f32(masked),
        ),
        Op::MinU => (op::GROUP_NON_UNIFORM_U_MIN, u32_ty, masked),
        Op::MaxU => (op::GROUP_NON_UNIFORM_U_MAX, u32_ty, masked),
        Op::MinI => (
            op::GROUP_NON_UNIFORM_S_MIN,
            ctx.b.ty_i32(),
            ctx.as_i32(masked),
        ),
        Op::MaxI => (
            op::GROUP_NON_UNIFORM_S_MAX,
            ctx.b.ty_i32(),
            ctx.as_i32(masked),
        ),
        Op::MinF => (
            op::GROUP_NON_UNIFORM_F_MIN,
            ctx.b.ty_f32(),
            ctx.as_f32(masked),
        ),
        Op::MaxF => (
            op::GROUP_NON_UNIFORM_F_MAX,
            ctx.b.ty_f32(),
            ctx.as_f32(masked),
        ),
        Op::And => (op::GROUP_NON_UNIFORM_BITWISE_AND, u32_ty, masked),
        Op::Or => (op::GROUP_NON_UNIFORM_BITWISE_OR, u32_ty, masked),
        Op::Xor => (op::GROUP_NON_UNIFORM_BITWISE_XOR, u32_ty, masked),
        Op::AddH => unreachable!(),
    };
    let r = ctx.b.emit_res(c, spv_op, ty, &[sg, gop, arg]);
    (r, ty, is_float, is_signed)
}

fn lower_shape(ctx: &mut LowerCtx<'_>, shape: Shape, own: bool) -> Result<SpvId, &'static str> {
    let (wave_op, src, mask, ident, prefix) = match shape {
        Shape::K(k) => return Ok(ctx.b.const_u32(k)),
        Shape::Value(v) => return ctx.u32_of(v),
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
            return Ok(ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[on, x, id]));
        }
        Shape::ActiveF64(lo, hi, mask, high) => {
            return lower_active_f64_sum(ctx, lo, hi, mask, high);
        }
        Shape::Active(op_k, src, mask, ident) => (op_k, src, mask, ident, None),
        Shape::Prefix(op_k, src, mask, ident, inclusive) => {
            (op_k, src, mask, ident, Some(inclusive))
        }
    };
    let (masked, is_half) = prepare_shape_input(ctx, wave_op, src, mask, ident, prefix)?;
    if is_half {
        return lower_half_sum(ctx, masked);
    }
    let (mut r, ty, is_float, is_signed) = emit_subgroup_shape(ctx, wave_op, masked, prefix);
    if is_split_exchange(ctx)
        && !(own && prefix.is_none() && wave_op == Op::Or && !all_lanes(ctx, ctx.cur_ir))
    {
        if !all_lanes(ctx, ctx.cur_ir) {
            dxil_lower::need(ctx.cur_ir);
            return Err("a wave reduction where not every lane runs");
        }
        let mut c = ctx.cur;
        r = match prefix {
            Some(_) => {
                let (total, _, _, _) = emit_subgroup_shape(ctx, wave_op, masked, None);
                let tb = if is_float || is_signed {
                    ctx.as_u32(total)
                } else {
                    total
                };
                let (lo_u32, _) = exchange_halves(ctx, &mut c, tb);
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
                ctx.b.emit_res(c, add_op, ty, &[r, add])
            }
            None => {
                let rb = if is_float || is_signed {
                    ctx.as_u32(r)
                } else {
                    r
                };
                let (lo_u32, hi_u32) = exchange_halves(ctx, &mut c, rb);
                let (lo, hi) = if is_float {
                    (ctx.as_f32(lo_u32), ctx.as_f32(hi_u32))
                } else if is_signed {
                    (ctx.as_i32(lo_u32), ctx.as_i32(hi_u32))
                } else {
                    (lo_u32, hi_u32)
                };
                combine_pair(ctx, c, wave_op, ty, lo, hi)
            }
        };
    }
    Ok(if is_float || is_signed {
        ctx.as_u32(r)
    } else {
        r
    })
}

fn f64_sum_local(
    ctx: &mut LowerCtx<'_>,
    lo: Value,
    hi: Value,
    mask: Value,
) -> Result<(SpvId, SpvId), &'static str> {
    if ctx.mesh_info.is_some() {
        return Err("a wave reduction in a mesh shader");
    }
    let m = *ctx
        .st
        .masks
        .get(&mask)
        .ok_or("a wave reduction's untracked mask")?;
    let on = ctx.eval_bool(m);
    let lo_v = ctx.u32_of(lo)?;
    let hi_v = ctx.u32_of(hi)?;
    let c = ctx.cur;
    let u32_ty = ctx.b.ty_u32();
    let uvec2_ty = ctx.b.ty_vec(ScalarTy::U32, 2);
    ctx.b.require_cap(cap::FLOAT64);
    let f64_ty = ctx.b.ty_f64();
    let z = ctx.b.const_u32(0);
    let lo_m = ctx.b.emit_res(c, op::SELECT, u32_ty, &[on, lo_v, z]);
    let hi_m = ctx.b.emit_res(c, op::SELECT, u32_ty, &[on, hi_v, z]);
    let pair = ctx
        .b
        .emit_res(c, op::COMPOSITE_CONSTRUCT, uvec2_ty, &[lo_m, hi_m]);
    let arg = ctx
        .b
        .emit_glsl(c, glsl_op::PACK_DOUBLE2X32, f64_ty, &[pair]);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM_ARITHMETIC);
    let sg = ctx.b.const_u32(scope::SUBGROUP);
    let sum = ctx.b.emit_res(
        c,
        op::GROUP_NON_UNIFORM_F_ADD,
        f64_ty,
        &[sg, group_op::REDUCE, arg],
    );
    let unpacked = ctx
        .b
        .emit_glsl(c, glsl_op::UNPACK_DOUBLE2X32, uvec2_ty, &[sum]);
    let r_lo = ctx
        .b
        .emit_res(c, op::COMPOSITE_EXTRACT, u32_ty, &[unpacked, 0]);
    let r_hi = ctx
        .b
        .emit_res(c, op::COMPOSITE_EXTRACT, u32_ty, &[unpacked, 1]);
    Ok((r_lo, r_hi))
}

fn finish_f64_sum(
    ctx: &mut LowerCtx<'_>,
    at: BlockId,
    lo0: SpvId,
    lo1: SpvId,
    hi0: SpvId,
    hi1: SpvId,
    high: bool,
) -> SpvId {
    let u32_ty = ctx.b.ty_u32();
    let uvec2_ty = ctx.b.ty_vec(ScalarTy::U32, 2);
    let f64_ty = ctx.b.ty_f64();
    let p0 = ctx
        .b
        .emit_res(at, op::COMPOSITE_CONSTRUCT, uvec2_ty, &[lo0, hi0]);
    let p1 = ctx
        .b
        .emit_res(at, op::COMPOSITE_CONSTRUCT, uvec2_ty, &[lo1, hi1]);
    let d0 = ctx.b.emit_glsl(at, glsl_op::PACK_DOUBLE2X32, f64_ty, &[p0]);
    let d1 = ctx.b.emit_glsl(at, glsl_op::PACK_DOUBLE2X32, f64_ty, &[p1]);
    let total = ctx.b.emit_res(at, op::F_ADD, f64_ty, &[d0, d1]);
    let u = ctx
        .b
        .emit_glsl(at, glsl_op::UNPACK_DOUBLE2X32, uvec2_ty, &[total]);
    let r_lo = ctx.b.emit_res(at, op::COMPOSITE_EXTRACT, u32_ty, &[u, 0]);
    let r_hi = ctx.b.emit_res(at, op::COMPOSITE_EXTRACT, u32_ty, &[u, 1]);
    if high { r_hi } else { r_lo }
}

fn lower_active_f64_sum(
    ctx: &mut LowerCtx<'_>,
    lo: Value,
    hi: Value,
    mask: Value,
    high: bool,
) -> Result<SpvId, &'static str> {
    let (r_lo, r_hi) = f64_sum_local(ctx, lo, hi, mask)?;
    if is_split_exchange(ctx) {
        if !all_lanes(ctx, ctx.cur_ir) {
            dxil_lower::need(ctx.cur_ir);
            return Err("a wave reduction where not every lane runs");
        }
        let mut c = ctx.cur;
        let ex = exchange_halves_batch(ctx, &mut c, &[r_lo, r_hi]);
        let ((lo0, lo1), (hi0, hi1)) = (ex[0], ex[1]);
        return Ok(finish_f64_sum(ctx, c, lo0, lo1, hi0, hi1, high));
    }
    Ok(if high { r_hi } else { r_lo })
}

fn half_sum_local(ctx: &mut LowerCtx<'_>, x: SpvId) -> Result<(SpvId, bool), &'static str> {
    let threads = ctx
        .threads
        .ok_or("a wave sum of 16-bit floats outside compute")?;
    if threads.iter().product::<u32>() % 64 != 0 {
        return Err("a wave sum of 16-bit floats in a wave that is not full");
    }
    let (halves, steps) = match (&ctx.exchange, ctx.wave_size) {
        (Some((_, false, _)), _) => (true, 5u32),
        (None, Some(64)) if ctx.p.wave64 => (false, 6u32),
        (None, Some(32)) if ctx.p.wave64 && dxil_lower::local_waves() => (false, 5u32),
        _ => return Err("a wave sum of 16-bit floats on these waves"),
    };
    let every = if halves {
        all_lanes(ctx, ctx.cur_ir)
    } else if dxil_lower::local_waves() {
        true
    } else {
        dxil_lower::all_lane_blocks(ctx.st)
            .is_some_and(|all| all.get(ctx.cur_ir).copied().unwrap_or(false))
    };
    if !every {
        dxil_lower::need(ctx.cur_ir);
        return Err("a wave sum of 16-bit floats where not every lane runs");
    }
    let c = ctx.cur;
    let u32_ty = ctx.b.ty_u32();
    let mut sum = x;
    for step in 0..steps {
        let mask = ctx.b.const_u32(1u32 << step);
        let theirs = shuffle_xor(ctx, c, sum, mask);
        sum = add_f16_low(ctx, c, sum, theirs);
    }
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
    let sg = ctx.b.const_u32(scope::SUBGROUP);
    let c0 = ctx.b.const_u32(0);
    let first = ctx
        .b
        .emit_res(c, op::GROUP_NON_UNIFORM_BROADCAST, u32_ty, &[sg, x, c0]);
    let high_m = ctx.b.const_u32(0xFFFF_0000);
    let low_m = ctx.b.const_u32(0xFFFF);
    let first_hi = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[first, high_m]);
    let sum_lo = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[sum, low_m]);
    let mine = ctx
        .b
        .emit_res(c, op::BITWISE_OR, u32_ty, &[first_hi, sum_lo]);
    Ok((mine, halves))
}

fn finish_half_sum(ctx: &mut LowerCtx<'_>, at: BlockId, lo: SpvId, hi: SpvId) -> SpvId {
    let u32_ty = ctx.b.ty_u32();
    let high_m = ctx.b.const_u32(0xFFFF_0000);
    let low_m = ctx.b.const_u32(0xFFFF);
    let total = add_f16_low(ctx, at, lo, hi);
    let total_lo = ctx.b.emit_res(at, op::BITWISE_AND, u32_ty, &[total, low_m]);
    let lo_hi = ctx.b.emit_res(at, op::BITWISE_AND, u32_ty, &[lo, high_m]);
    ctx.b
        .emit_res(at, op::BITWISE_OR, u32_ty, &[lo_hi, total_lo])
}

fn lower_half_sum(ctx: &mut LowerCtx<'_>, x: SpvId) -> Result<SpvId, &'static str> {
    let (mine, halves) = half_sum_local(ctx, x)?;
    if !halves {
        return Ok(mine);
    }
    let mut c = ctx.cur;
    let (lo, hi) = exchange_halves(ctx, &mut c, mine);
    Ok(finish_half_sum(ctx, c, lo, hi))
}

fn add_f16_low(ctx: &mut LowerCtx<'_>, at: BlockId, a: SpvId, b: SpvId) -> SpvId {
    let f32_ty = ctx.b.ty_f32();
    let vec2_f32 = ctx.b.ty_vec(ScalarTy::F32, 2);
    let u32_ty = ctx.b.ty_u32();
    let ua = ctx
        .b
        .emit_glsl(at, glsl_op::UNPACK_HALF2X16, vec2_f32, &[a]);
    let ub = ctx
        .b
        .emit_glsl(at, glsl_op::UNPACK_HALF2X16, vec2_f32, &[b]);
    let fa = ctx.b.emit_res(at, op::COMPOSITE_EXTRACT, f32_ty, &[ua, 0]);
    let fb = ctx.b.emit_res(at, op::COMPOSITE_EXTRACT, f32_ty, &[ub, 0]);
    let sum = ctx.b.emit_res(at, op::F_ADD, f32_ty, &[fa, fb]);
    if ctx.mode16 == Some(3) {
        let saved = ctx.cur;
        ctx.cur = at;
        let bits = super::lower_alu::f16_narrow(ctx, sum);
        ctx.cur = saved;
        return bits;
    }
    let z = ctx.b.const_f32(0);
    let pair = ctx
        .b
        .emit_res(at, op::COMPOSITE_CONSTRUCT, vec2_f32, &[sum, z]);
    ctx.b.emit_glsl(at, glsl_op::PACK_HALF2X16, u32_ty, &[pair])
}

fn combine_pair(
    ctx: &mut LowerCtx<'_>,
    at: BlockId,
    wave_op: Op,
    ty: SpvId,
    lo: SpvId,
    hi: SpvId,
) -> SpvId {
    match wave_op {
        Op::AddU => ctx.b.emit_res(at, op::I_ADD, ty, &[lo, hi]),
        Op::AddF => ctx.b.emit_res(at, op::F_ADD, ty, &[lo, hi]),
        Op::Or => ctx.b.emit_res(at, op::BITWISE_OR, ty, &[lo, hi]),
        Op::And => ctx.b.emit_res(at, op::BITWISE_AND, ty, &[lo, hi]),
        Op::Xor => ctx.b.emit_res(at, op::BITWISE_XOR, ty, &[lo, hi]),
        Op::MinU => ctx.b.emit_glsl(at, glsl_op::U_MIN, ty, &[lo, hi]),
        Op::MaxU => ctx.b.emit_glsl(at, glsl_op::U_MAX, ty, &[lo, hi]),
        Op::MinI => ctx.b.emit_glsl(at, glsl_op::S_MIN, ty, &[lo, hi]),
        Op::MaxI => ctx.b.emit_glsl(at, glsl_op::S_MAX, ty, &[lo, hi]),
        Op::MinF => ctx.b.emit_glsl(at, glsl_op::N_MIN, ty, &[lo, hi]),
        Op::MaxF => ctx.b.emit_glsl(at, glsl_op::N_MAX, ty, &[lo, hi]),
        Op::AddH => unreachable!(),
    }
}

fn first_lane_mask(ctx: &mut LowerCtx<'_>, active: SpvId) -> (SpvId, SpvId) {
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

fn first_lane(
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

fn quad_read(ctx: &mut LowerCtx<'_>, at: BlockId, x: SpvId, pick: [u32; 4]) -> SpvId {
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

fn dpp_write_mask(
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

fn shuffle(ctx: &mut LowerCtx<'_>, at: BlockId, val: SpvId, lane: SpvId) -> SpvId {
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM_SHUFFLE);
    let u32_ty = ctx.b.ty_u32();
    let sg = ctx.b.const_u32(scope::SUBGROUP);
    ctx.b
        .emit_res(at, op::GROUP_NON_UNIFORM_SHUFFLE, u32_ty, &[sg, val, lane])
}

fn shuffle_xor(ctx: &mut LowerCtx<'_>, at: BlockId, val: SpvId, mask: SpvId) -> SpvId {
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

fn shuffle_relative(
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

fn host_lane_id(ctx: &mut LowerCtx<'_>, at: BlockId) -> SpvId {
    ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
    let u32_ty = ctx.b.ty_u32();
    let var = ctx.builtin_var(
        storage::INPUT,
        builtin::SUBGROUP_LOCAL_INVOCATION_ID,
        u32_ty,
    );
    ctx.b.emit_res(at, op::LOAD, u32_ty, &[var])
}

fn console_thread_in_entry(ctx: &mut LowerCtx<'_>) -> SpvId {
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

pub(super) fn console_lane_in(ctx: &mut LowerCtx<'_>, at: BlockId) -> SpvId {
    if ctx.mesh_info.is_some() {
        if let Some(cl) = ctx.clane {
            return cl;
        }
        let e = ctx.entry;
        let u32_ty = ctx.b.ty_u32();
        let flat = match ctx.flat_tid {
            Some(id) => id,
            None => {
                let var = ctx.builtin_var(storage::INPUT, builtin::LOCAL_INVOCATION_INDEX, u32_ty);
                let id = ctx.b.emit_res(e, op::LOAD, u32_ty, &[var]);
                ctx.flat_tid = Some(id);
                id
            }
        };
        let mask = ctx.b.const_u32(if ctx.native.wave64 { 63 } else { 31 });
        let cl = ctx.b.emit_res(e, op::BITWISE_AND, u32_ty, &[flat, mask]);
        ctx.clane = Some(cl);
        return cl;
    }
    if ctx.exchange.is_none() {
        return host_lane_id(ctx, at);
    }
    if let Some(cl) = ctx.clane {
        return cl;
    }
    let e = ctx.entry;
    let u32_ty = ctx.b.ty_u32();
    let tid = console_thread_in_entry(ctx);
    let c63 = ctx.b.const_u32(63);
    let cl = ctx.b.emit_res(e, op::BITWISE_AND, u32_ty, &[tid, c63]);
    ctx.clane = Some(cl);
    cl
}

fn exchange_pair(ctx: &mut LowerCtx<'_>, slot: u32) -> SpvId {
    if let Some(p) = ctx.pair {
        return p;
    }
    let e = ctx.entry;
    let u32_ty = ctx.b.ty_u32();
    let tid = console_thread_in_entry(ctx);
    let c6 = ctx.b.const_u32(6);
    let wave_idx = ctx
        .b
        .emit_res(e, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[tid, c6]);
    let per_wave = ctx.exchange_pairs.max(1);
    let off = if per_wave == 1 {
        let c1 = ctx.b.const_u32(1);
        ctx.b
            .emit_res(e, op::SHIFT_LEFT_LOGICAL, u32_ty, &[wave_idx, c1])
    } else {
        let stride = ctx.b.const_u32(2 * per_wave);
        ctx.b.emit_res(e, op::I_MUL, u32_ty, &[wave_idx, stride])
    };
    let base = ctx.b.const_u32(slot);
    let pair = ctx.b.emit_res(e, op::I_ADD, u32_ty, &[base, off]);
    ctx.pair = Some(pair);
    pair
}

pub(super) fn is_split_exchange(ctx: &LowerCtx<'_>) -> bool {
    ctx.exchange.as_ref().is_some_and(|e| !e.1)
}

pub(super) fn all_lanes(ctx: &LowerCtx<'_>, ir_block: usize) -> bool {
    match &ctx.exchange {
        Some((_, _, all)) => all.get(ir_block).copied().unwrap_or(false),
        None => true,
    }
}

fn guard_bool(ctx: &LowerCtx<'_>, ir_b: usize, inst_idx: usize) -> Option<Bool> {
    if ctx.unguarded {
        return None;
    }
    ctx.st
        .guards
        .get(ir_b)
        .and_then(|g| g.get(inst_idx))
        .and_then(|&o| o)
        .filter(|&c| c != Bool::TRUE)
}

fn is_in_section(ctx: &LowerCtx<'_>, ir_b: usize, inst_idx: usize) -> bool {
    ctx.sections
        .get(&ir_b)
        .is_some_and(|m| m.iter().any(|(&s, sec)| inst_idx >= s && inst_idx < sec.end))
}

fn blocks_lookahead(q: &Inst, stop_on_exec: bool) -> bool {
    let name = q.name();
    if name == "s_barrier"
        || name == "s_sendmsg"
        || sites::Synthetic::of(&q.machine).is_some()
        || (matches!(&q.fields, Fields::Image { .. }) && name.starts_with("image_bvh"))
        || matches!(&q.fields, Fields::Exp { .. })
    {
        return true;
    }
    if matches!(&q.fields, Fields::Ds { .. })
        && !name.starts_with("ds_swizzle")
        && !name.contains("permute")
    {
        return true;
    }
    stop_on_exec
        && q.writes
            .iter()
            .any(|&(r, _)| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1))
}

fn try_existing_u32(ctx: &mut LowerCtx<'_>, v: Value) -> Option<SpvId> {
    match ctx.get(v) {
        SVal::U32(id) => {
            ctx.read_vals.insert(v);
            Some(id)
        }
        SVal::Bool(id) => {
            ctx.read_vals.insert(v);
            let u32_ty = ctx.b.ty_u32();
            let one = ctx.b.const_u32(1);
            let zero = ctx.b.const_u32(0);
            Some(ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[id, one, zero]))
        }
        SVal::Missing(_) => None,
    }
}

fn try_existing_operand(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    opnd: &Operand,
) -> Option<SpvId> {
    match *opnd {
        Operand::Vector { reg, .. } => {
            let v = inst.read(Reg::V(reg))?;
            try_existing_u32(ctx, v)
        }
        Operand::Scalar { code, .. } => {
            if code == NULL {
                return Some(ctx.b.const_u32(0));
            }
            let v = inst.read(Reg::S(code))?;
            try_existing_u32(ctx, v)
        }
        Operand::Const(c) => ctx.inline_const(c),
        Operand::Literal(x) => Some(ctx.b.const_u32(x)),
        Operand::Attr { .. } => None,
    }
}

fn cur_guard(ctx: &mut LowerCtx<'_>) -> Option<SpvId> {
    let cond = guard_bool(ctx, ctx.cur_ir, ctx.cur_inst)?;
    Some(ctx.eval_bool(cond))
}

fn combine_guard(ctx: &mut LowerCtx<'_>, a: Option<SpvId>, b: Option<SpvId>) -> Option<SpvId> {
    match (a, b) {
        (Some(x), Some(y)) => {
            let bool_ty = ctx.b.ty_bool();
            Some(ctx.b.emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[x, y]))
        }
        (x, y) => x.or(y),
    }
}

fn read_operand(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    opnd: &Operand,
) -> Result<SpvId, &'static str> {
    match *opnd {
        Operand::Vector { reg, .. } => {
            let v = inst.read(Reg::V(reg)).ok_or("unread vector operand")?;
            ctx.u32_of(v)
        }
        Operand::Scalar { code, .. } => {
            if code == NULL {
                return Ok(ctx.b.const_u32(0));
            }
            let v = inst.read(Reg::S(code)).ok_or("unread scalar operand")?;
            ctx.u32_of(v)
        }
        Operand::Const(c) => ctx.inline_const(c).ok_or("unsupported inline constant"),
        Operand::Literal(x) => Ok(ctx.b.const_u32(x)),
        Operand::Attr { .. } => Err("unexpected attr operand"),
    }
}

fn implicit_derivatives(name: &str) -> bool {
    matches!(
        name,
        "image_sample"
            | "image_sample_o"
            | "image_sample_cl"
            | "image_sample_b"
            | "image_sample_b_cl"
    )
}

fn quad_swizzle(offset: u32) -> bool {
    offset & 0x8000 != 0
        || (offset & 0x1C == 0x1C && offset & 0x380 == 0 && ((offset >> 10) & 0x1F) < 4)
}

fn reads_mask_as_data(st: &Structured, i: &Inst) -> bool {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let ops: Vec<&Operand> = match &i.fields {
        Fields::Sop { .. }
            if i.writes
                .iter()
                .any(|&(r, w)| matches!(r, Reg::S(_)) && is_mask(w)) =>
        {
            return false;
        }
        Fields::Sop { src, .. } => src.iter().collect(),
        Fields::Valu(v) if i.name() != "v_cndmask_b32" && !i.name().contains("_co_ci_") => {
            v.src.iter().collect()
        }
        _ => return false,
    };
    ops.into_iter().any(|opnd| match *opnd {
        Operand::Scalar { code, .. } if code != NULL => i.read(Reg::S(code)).is_some_and(is_mask),
        _ => false,
    })
}

fn readfirstlane_elided(ctx: &LowerCtx<'_>, ir_b: usize, inst_idx: usize, inst: &Inst) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    match v.src.first() {
        Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)).is_some_and(|x| {
            ctx.split_facts.own_alike.contains(&x)
                || ctx.split_facts.uniform.contains(&x)
                || (ctx.split_facts.made_of.reads.contains(&(ir_b, inst_idx))
                    && ctx.made.contains_key(&x))
        }),
        Some(_) => true,
        None => false,
    }
}

fn prune_made(p: &crate::ir::Program, mut made: dxil_lower::Made) -> dxil_lower::Made {
    if made.reads.is_empty() {
        return dxil_lower::Made::default();
    }
    let mut def_inst: std::collections::HashMap<Value, (usize, usize)> =
        std::collections::HashMap::new();
    for &(b, i) in &made.evals {
        for &(_, w) in &p.blocks[b].insts[i].writes {
            def_inst.insert(w, (b, i));
        }
    }
    let mut def_phi: std::collections::HashMap<Value, &[Value]> = std::collections::HashMap::new();
    for blk in &p.blocks {
        for phi in &blk.phis {
            if made.makes.contains(&phi.value) {
                def_phi.insert(phi.value, &phi.args);
            }
        }
    }
    let mut needed: HashSet<Value> = HashSet::new();
    let mut work: Vec<Value> = Vec::new();
    for &(b, i) in &made.reads {
        let inst = &p.blocks[b].insts[i];
        if let Fields::Valu(v) = &inst.fields
            && let Some(&Operand::Vector { reg, .. }) = v.src.first()
            && let Some(x) = inst.read(Reg::V(reg))
            && made.makes.contains(&x)
            && needed.insert(x)
        {
            work.push(x);
        }
    }
    while let Some(v) = work.pop() {
        if let Some(args) = def_phi.get(&v) {
            for &a in *args {
                if made.makes.contains(&a) && needed.insert(a) {
                    work.push(a);
                }
            }
        }
        if let Some(&(b, i)) = def_inst.get(&v) {
            let inst = &p.blocks[b].insts[i];
            let regs: Vec<u8> = match &inst.fields {
                Fields::Valu(va) => va
                    .src
                    .iter()
                    .filter_map(|opnd| match *opnd {
                        Operand::Vector { reg, .. } => Some(reg),
                        _ => None,
                    })
                    .collect(),
                Fields::Buffer {
                    addr: Operand::Vector { reg, dwords },
                    offen,
                    idxen,
                    ..
                } if *offen || *idxen => (*reg..*reg + *dwords).collect(),
                Fields::Image { addr, .. } => addr
                    .iter()
                    .flat_map(|opnd| match *opnd {
                        Operand::Vector { reg, dwords } => reg..reg + dwords,
                        _ => 0..0,
                    })
                    .collect(),
                _ => Vec::new(),
            };
            for reg in regs {
                if let Some(y) = inst.read(Reg::V(reg))
                    && made.makes.contains(&y)
                    && needed.insert(y)
                {
                    work.push(y);
                }
            }
        }
    }
    made.makes.retain(|v| needed.contains(v));
    made.evals
        .retain(|&(b, i)| p.blocks[b].insts[i].writes.iter().any(|(_, w)| needed.contains(w)));
    made.reads.retain(|&(b, i)| {
        let inst = &p.blocks[b].insts[i];
        matches!(&inst.fields, Fields::Valu(v) if matches!(v.src.first(), Some(&Operand::Vector { reg, .. }) if inst.read(Reg::V(reg)).is_some_and(|x| needed.contains(&x))))
    });
    made
}

fn lane_constant_masks(st: &Structured) -> bool {
    let whens = st.exits.iter().filter_map(|e| match *e {
        LaneExit::Branch { when, .. } => Some(when),
        _ => None,
    });
    let mut work: Vec<Bool> = st
        .guards
        .iter()
        .flatten()
        .flatten()
        .copied()
        .chain(whens)
        .collect();
    let (mut seen, mut joins) = (HashSet::new(), HashSet::new());
    while let Some(g) = work.pop() {
        if !seen.insert(g) {
            continue;
        }
        for a in st.bools.support(g) {
            match a {
                Atom::Opaque(..) | Atom::Constant(_) => return true,
                Atom::Phi(id) if joins.insert(id) => {
                    if let Some(edges) = st.phi_masks.get(&id) {
                        work.extend(edges.iter().copied());
                    }
                }
                _ => {}
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit_spirv::SpirvOptions;
    use crate::native::{ComputeIo, NativeProgram};

    fn with_host_wave32<R>(wave32: bool, f: impl FnOnce() -> R) -> R {
        let was = dxil_lower::TEST_HOST_WAVE32.replace(Some(wave32));
        let r = f();
        dxil_lower::TEST_HOST_WAVE32.set(was);
        r
    }

    fn plan_cs(words: &[u32], wave64: bool, threads: [u32; 3], rsrc2: u32) -> (crate::ir::Program, WavePlan) {
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo { threads, rsrc2 }),
            code,
        };
        let p = crate::spill::build(&native).expect("build cs ir");
        let st = crate::structure::structure(&p).expect("structure cs");
        let io = crate::io::raise(&p, &native).expect("raise cs io");
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("track cs resources");
        let ctx = LowerCtx::new(
            &native,
            &p,
            &st,
            &io,
            &res,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
            SpirvOptions::default(),
            by_hash::Rules::default(),
        );
        let plan = plan_wave(&ctx);
        (p, plan)
    }

    #[test]
    fn split_facts_populated_for_wave32_split_and_empty_for_wave64() {
        let words: &[u32] = &[0x7e02_0200, 0x7e02_0501, 0xbf81_0000];
        with_host_wave32(false, || {
            let (_, plan) = plan_cs(words, true, [64, 1, 1], 0);
            assert!(!plan.split_wave64);
            assert_eq!(plan.required_subgroup_size, Some(64));
            assert!(plan.split_facts.uniform.is_empty());
            assert!(plan.split_facts.own_alike.is_empty());
            assert!(plan.split_facts.lds_left.reads.is_empty());
        });
        with_host_wave32(true, || {
            let (_, small) = plan_cs(words, true, [32, 1, 1], 0);
            assert!(small.split_wave64);
            assert!(small.split_facts.uniform.is_empty());
            assert!(small.split_facts.own_alike.is_empty());
            let (p, plan) = plan_cs(words, true, [64, 1, 1], 0);
            assert!(plan.split_wave64);
            assert_eq!(plan.required_subgroup_size, Some(32));
            let v1 = p.blocks[0].insts[0].write(Reg::V(1)).expect("v_mov_b32 writes v1");
            assert!(plan.split_facts.uniform.contains(&v1));
            let st = crate::structure::structure(&p).expect("structure");
            let made = dxil_lower::scalar_made(&p, &st, &plan.all_lanes, &[]);
            assert!(made.makes.contains(&v1));
            assert!(made.reads.contains(&(0, 1)));
        });
    }

    #[test]
    fn split_facts_computes_lds_left_only_when_split_lds() {
        let words: &[u32] = &[
            0xd828_0000,
            0x0000_0200,
            0xd8d8_0000,
            0x0300_0000,
            0xd8d8_0000,
            0x0400_0000,
            0xbf81_0000,
        ];
        with_host_wave32(false, || {
            let (_, plan) = plan_cs(words, true, [64, 1, 1], 1 << 15);
            assert!(!plan.split_lds);
            assert!(plan.split_facts.lds_left.reads.is_empty());
        });
        with_host_wave32(true, || {
            let (_, plan) = plan_cs(words, true, [64, 1, 1], 1 << 15);
            assert!(plan.split_lds);
            assert!(plan.split_facts.uniform.is_empty());
            assert!(!plan.split_facts.lds_left.reads.contains(&(0, 1)));
            assert!(plan.split_facts.lds_left.reads.contains(&(0, 2)));
        });
    }
}

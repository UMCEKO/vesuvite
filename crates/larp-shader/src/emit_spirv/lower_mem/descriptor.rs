use super::*;

pub(super) fn is_vgpr_value(ctx: &LowerCtx<'_>, v: Value) -> bool {
    ctx.def_block.get(&v).is_some_and(|&b| {
        ctx.p.blocks[b].insts.iter().any(|i| {
            i.writes
                .iter()
                .any(|w| w.1 == v && matches!(w.0, Reg::V(_)))
        })
    })
}

pub(super) fn is_non_uniform_load(ctx: &LowerCtx<'_>, load: Site) -> bool {
    if ctx.res.waterfall.loads.contains(&load) {
        return true;
    }
    if let Some(a) = ctx.scalar.get(&load) {
        if let Some(rp) = ctx.native.layout.get(a.param)
            && matches!(rp.root, RootType::ResourceHeap | RootType::SamplerHeap)
        {
            return true;
        }
        if let Some(dyn_v) = a.dynamic
            && is_vgpr_value(ctx, dyn_v)
        {
            return true;
        }
    }
    false
}

pub(super) fn is_source_non_uniform(ctx: &LowerCtx<'_>, src: &Source) -> bool {
    match src {
        Source::Loaded { load, .. } => is_non_uniform_load(ctx, *load),
        Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => true,
        Source::Phi { args, .. } | Source::Select { args, .. } => {
            args.iter().any(|a| is_source_non_uniform(ctx, a))
        }
        Source::Built { .. } | Source::Constant(_) => false,
    }
}

pub(super) fn resolve_raw_target(
    ctx: &mut LowerCtx<'_>,
    src: &Source,
    uav: bool,
    is_cbv: bool,
) -> Result<RawTarget, Why> {
    if let Source::Built { address, .. } = src {
        let rp = *ctx
            .native
            .layout
            .get(address.param)
            .ok_or("a descriptor built around a table in the code")?;
        if rp.root != RootType::Descriptor {
            return Err("a typed root view");
        }
        let kind = ctx
            .native
            .used
            .iter()
            .find(|u| u.user_data == rp.user_data)
            .map(|u| u.kind);
        let desc_kind = match (kind, uav, is_cbv) {
            (Some(ResourceType::Cbv) | None, false, true) => RootDescKind::Cbv,
            (Some(ResourceType::Srv), false, _) => RootDescKind::Srv,
            (Some(ResourceType::Uav), _, _) => RootDescKind::Uav,
            (Some(ResourceType::Srv), true, _) => return Err("a write through a root SRV"),
            _ => return Err("a typed root view"),
        };
        let (addr, size) = ctx.bda_root(desc_kind, rp.slot);
        return Ok(RawTarget::Bda {
            addr,
            size,
            read_only: desc_kind != RootDescKind::Uav,
        });
    }
    let note_as_slot = uav || is_cbv;
    let (slot, non_uniform) = resolve_slot(ctx, src, false, note_as_slot)?;
    Ok(RawTarget::Set0 { slot, non_uniform })
}

pub(super) fn source_raw_index(ctx: &mut LowerCtx<'_>, src: &Source, sampler: bool) -> Result<SpvId, Why> {
    match src {
        Source::Loaded { load, first } => heap_index(ctx, *load, *first, sampler),
        Source::Phi { block, args } => descriptor_phi(ctx, *block, args, sampler, 8),
        Source::Select { scc, args } => select_index(ctx, *scc, args, sampler),
        Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
            lane_heap_index(ctx, src, sampler)
        }
        Source::Constant(_) => Err("a constant resource descriptor"),
        Source::Built { .. } => Err("a typed root view"),
    }
}

pub(super) fn resolve_raw_target_and_shift(
    ctx: &mut LowerCtx<'_>,
    src: &Source,
    uav: bool,
    is_cbv: bool,
    cached_raw: Option<SpvId>,
) -> Result<(RawTarget, Option<SpvId>), Why> {
    if matches!(src, Source::Built { .. }) {
        let target = resolve_raw_target(ctx, src, uav, is_cbv)?;
        return Ok((target, None));
    }
    let non_uniform = is_source_non_uniform(ctx, src);
    let raw = match cached_raw {
        Some(id) => id,
        None => source_raw_index(ctx, src, false)?,
    };
    let note_as_slot = uav || is_cbv;
    let (slot, shift) = if through_tables(ctx, src, false) {
        let (is_in, heap_slot, offset) = in_heap(ctx, raw);
        let sh = shift_at(ctx, raw);
        let u32_ty = ctx.b.ty_u32();
        let shift = ctx
            .b
            .emit_res(ctx.cur, op::SELECT, u32_ty, &[is_in, offset, sh]);
        let slot = if note_as_slot {
            note_slot(ctx, src);
            raw
        } else {
            heap_slot
        };
        (slot, shift)
    } else {
        if note_as_slot {
            note_slot(ctx, src);
        }
        (raw, shift_at(ctx, raw))
    };
    Ok((RawTarget::Set0 { slot, non_uniform }, Some(shift)))
}

pub(super) fn resolve_slot(
    ctx: &mut LowerCtx<'_>,
    src: &Source,
    sampler: bool,
    note_as_slot: bool,
) -> Result<(SpvId, bool), Why> {
    let non_uniform = is_source_non_uniform(ctx, src);
    let raw = source_raw_index(ctx, src, sampler)?;
    let slot = if sampler {
        raw
    } else if note_as_slot {
        note_slot(ctx, src);
        raw
    } else if through_tables(ctx, src, false) {
        in_heap(ctx, raw).1
    } else {
        raw
    };
    Ok((slot, non_uniform))
}

pub(super) fn in_heap(ctx: &mut LowerCtx<'_>, entry: SpvId) -> (SpvId, SpvId, SpvId) {
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let flag = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, entry, 31);
    let z0 = ctx.b.const_u32(0);
    let is_in = ctx
        .b
        .emit_res(ctx.cur, op::I_NOT_EQUAL, bool_ty, &[flag, z0]);
    let heap_slot = ctx.b.const_u32(heap_view_slot());
    let slot = ctx
        .b
        .emit_res(ctx.cur, op::SELECT, u32_ty, &[is_in, heap_slot, entry]);
    let offset = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, entry, 4);
    (is_in, slot, offset)
}

pub(super) fn through_tables(ctx: &LowerCtx<'_>, src: &Source, all: bool) -> bool {
    let leaves = src.leaves();
    let tabled = |leaf: &&Source| match leaf {
        Source::Loaded { load, .. } | Source::Fetched { load, .. } => ctx
            .scalar
            .get(load)
            .and_then(|a| ctx.native.layout.get(a.param))
            .is_some_and(|p| p.root == RootType::Table),
        _ => false,
    };
    if all {
        !leaves.is_empty() && leaves.iter().all(tabled)
    } else {
        leaves.iter().any(tabled)
    }
}

pub(super) fn note_slot(ctx: &mut LowerCtx<'_>, src: &Source) {
    for leaf in src.leaves() {
        let (Source::Loaded { load, first } | Source::Fetched { load, first }) = leaf else {
            continue;
        };
        let Some(a) = ctx.scalar.get(load) else {
            continue;
        };
        let Some(rp) = ctx.native.layout.get(a.param) else {
            continue;
        };
        if rp.root != RootType::Table {
            continue;
        }
        let fixed = matches!(leaf, Source::Loaded { .. })
            && a.dynamic.is_none()
            && !ctx.res.waterfall.loads.contains(load);
        let entry = if fixed {
            (a.offset / 4 + u32::from(*first)) / 8
        } else {
            EVERY_ENTRY
        };
        ctx.slot_entries.insert((rp.slot, entry));
    }
}

pub(super) fn table_place(ctx: &LowerCtx<'_>, src: &Source) -> Option<(u8, u32)> {
    let Source::Loaded { load, first } = src else {
        return None;
    };
    let a = ctx.scalar.get(load)?;
    let rp = ctx.native.layout.get(a.param)?;
    (rp.root == RootType::Table && a.dynamic.is_none())
        .then(|| (rp.slot, a.offset / 4 + u32::from(*first)))
}

pub(super) fn note_constants(ctx: &mut LowerCtx<'_>, src: &Source, end: Option<u32>) {
    let Some(place) = table_place(ctx, src) else {
        return;
    };
    let e = ctx.constant_reads.entry(place).or_insert((0, 0));
    match end {
        Some(end) => e.0 = e.0.max(end),
        None => e.1 += 1,
    }
}

pub(super) fn table_constants(
    ctx: &mut LowerCtx<'_>,
    src: &Source,
) -> Result<Option<(SpvId, bool, SpvId)>, Why> {
    if !through_tables(ctx, src, false) {
        return Ok(None);
    }
    if !through_tables(ctx, src, true) {
        return Err("a constant view chosen between a table's and another descriptor");
    }
    if matches!(src, Source::Built { .. } | Source::Constant(_)) {
        return Ok(None);
    }
    let non_uniform = is_source_non_uniform(ctx, src);
    let entry = match src {
        Source::Loaded { load, first } => heap_index(ctx, *load, *first, false)?,
        Source::Phi { block, args } => descriptor_phi(ctx, *block, args, false, 8)?,
        Source::Select { scc, args } => select_index(ctx, *scc, args, false)?,
        Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
            lane_heap_index(ctx, src, false)?
        }
        Source::Built { .. } | Source::Constant(_) => return Ok(None),
    };
    let (is_in, slot, offset) = in_heap(ctx, entry);
    let u32_ty = ctx.b.ty_u32();
    let zero = ctx.b.const_u32(0);
    let at = ctx
        .b
        .emit_res(ctx.cur, op::SELECT, u32_ty, &[is_in, offset, zero]);
    Ok(Some((slot, non_uniform, at)))
}

pub(super) fn load_addr_and_root(
    ctx: &mut LowerCtx<'_>,
    load: Site,
    first: u8,
) -> Result<(RootType, SpvId), Why> {
    let a = *ctx
        .scalar
        .get(&load)
        .ok_or("an untracked descriptor load")?;
    let root = match ctx.native.layout.get(a.param).map(|p| p.root) {
        Some(r @ (RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap)) => r,
        _ => return Err("a descriptor outside the heaps"),
    };
    let li = &ctx.p.blocks[load.0].insts[load.1];
    let Fields::Smem {
        base,
        offset,
        soffset,
        ..
    } = &li.fields
    else {
        return Err("a descriptor load");
    };
    let Operand::Scalar { code, .. } = *base else {
        return Err("a descriptor load");
    };
    let base_v = li.read(Reg::S(code)).ok_or("a descriptor load")?;
    let mut addr = ctx.u32_of(base_v)?;
    let k = ctx
        .b
        .const_u32((*offset as u32).wrapping_add(4 * u32::from(first)));
    addr = emit_u32_bin(ctx, op::I_ADD, addr, k);
    if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
        let so = operand_u32(ctx, li, soffset)?;
        addr = emit_u32_bin(ctx, op::I_ADD, addr, so);
    }
    Ok((root, addr))
}

pub(super) fn fetched_addr_and_root(
    ctx: &mut LowerCtx<'_>,
    load: Site,
    first: u8,
) -> Result<(RootType, SpvId), Why> {
    const WHY: Why = "a per-lane descriptor load";
    let a = *ctx
        .scalar
        .get(&load)
        .ok_or("an untracked descriptor load")?;
    let root = match ctx.native.layout.get(a.param).map(|p| p.root) {
        Some(r @ (RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap)) => r,
        _ => return Err("a descriptor outside the heaps"),
    };
    let li = &ctx.p.blocks[load.0].insts[load.1];
    let Fields::Flat {
        addr: Some(Operand::Vector { reg, .. }),
        saddr,
        offset,
        ..
    } = li.fields
    else {
        return Err(WHY);
    };
    let mut at = ctx.u32_of(li.read(Reg::V(reg)).ok_or(WHY)?)?;
    if let Some(Operand::Scalar { code, .. }) = saddr
        && code != NULL
    {
        let base = ctx.u32_of(li.read(Reg::S(code)).ok_or(WHY)?)?;
        at = emit_u32_bin(ctx, op::I_ADD, base, at);
    }
    let k = ctx
        .b
        .const_u32((offset as i32 as u32).wrapping_add(4 * u32::from(first)));
    at = emit_u32_bin(ctx, op::I_ADD, at, k);
    Ok((root, at))
}

pub(super) fn heap_index(ctx: &mut LowerCtx<'_>, load: Site, first: u8, sampler: bool) -> Result<SpvId, Why> {
    let (root, addr) = load_addr_and_root(ctx, load, first)?;
    Ok(heap_slot(ctx, root, addr, sampler))
}

pub(super) fn fetched_index(
    ctx: &mut LowerCtx<'_>,
    load: Site,
    first: u8,
    sampler: bool,
) -> Result<SpvId, Why> {
    let (root, addr) = fetched_addr_and_root(ctx, load, first)?;
    Ok(heap_slot(ctx, root, addr, sampler))
}

pub(super) fn heap_slot(ctx: &mut LowerCtx<'_>, root: RootType, addr: SpvId, sampler: bool) -> SpvId {
    let shift = ctx.b.const_u32(if sampler { 4 } else { 5 });
    let index = emit_u32_bin(ctx, op::SHIFT_RIGHT_LOGICAL, addr, shift);
    if sampler {
        return emit_umin_u32_c(ctx, index, SAMPLER_HEAP_CLAMP);
    }
    match root {
        RootType::Table => {
            note_layer_srv(ctx, SLOT_TABLES);
            let byte = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, index, 2);
            let (t_addr, t_size) = ctx.bda_global(GLOBAL_OFF_TABLES);
            ctx.load_bda_u32_checked(t_addr, t_size, byte, true)
        }
        RootType::ResourceHeap => match view_title_limit() {
            0 => index,
            limit => emit_umin_u32_c(ctx, index, limit),
        },
        _ => index,
    }
}

pub(super) fn select_index(
    ctx: &mut LowerCtx<'_>,
    scc: Value,
    args: &[Source],
    sampler: bool,
) -> Result<SpvId, Why> {
    let [
        Source::Loaded { load: a, first: fa },
        Source::Loaded { load: b, first: fb },
    ] = args[..]
    else {
        return Err("a descriptor chosen by a condition");
    };
    let cond = ctx.bool_of(scc)?;
    let set = heap_index(ctx, a, fa, sampler)?;
    let clear = heap_index(ctx, b, fb, sampler)?;
    let u32_ty = ctx.b.ty_u32();
    Ok(ctx
        .b
        .emit_res(ctx.cur, op::SELECT, u32_ty, &[cond, set, clear]))
}

// Computes pure-arithmetic addresses in predecessor tails so terminated blocks are never split.
pub(super) fn descriptor_phi(
    ctx: &mut LowerCtx<'_>,
    block: usize,
    args: &[Source],
    sampler: bool,
    depth: u32,
) -> Result<SpvId, Why> {
    let (root, addr) = descriptor_phi_addr(ctx, block, args, depth)?;
    Ok(heap_slot(ctx, root, addr, sampler))
}

pub(super) fn descriptor_phi_addr(
    ctx: &mut LowerCtx<'_>,
    block: usize,
    args: &[Source],
    depth: u32,
) -> Result<(RootType, SpvId), Why> {
    const WHY: Why = "a descriptor chosen by control flow";
    let mut incoming = Vec::new();
    let mut common_root: Option<RootType> = None;
    let preds = ctx.p.blocks[block].preds.clone();
    for (&q, arg) in preds.iter().zip(args) {
        if ctx.block_map[q].is_none() {
            continue;
        }
        let pred_blk = ctx.tail_map[q].or(ctx.block_map[q]).ok_or(WHY)?;
        let (r, addr) = match arg {
            Source::Loaded { load, first } => {
                let saved = ctx.cur();
                ctx.set_cur(pred_blk);
                let res = load_addr_and_root(ctx, *load, *first);
                ctx.set_cur(saved);
                res?
            }
            Source::Phi {
                block: inner,
                args: inner_args,
            } if depth > 0 => descriptor_phi_addr(ctx, *inner, inner_args, depth - 1)?,
            _ => return Err(WHY),
        };
        if let Some(prev) = common_root
            && prev != r
        {
            return Err(WHY);
        }
        common_root = Some(r);
        incoming.push((addr, pred_blk));
    }
    let root = common_root.ok_or(WHY)?;
    let join = ctx.block_map[block].ok_or(WHY)?;
    let u32_ty = ctx.b.ty_u32();
    let ptr_u32 = ctx.b.ty_ptr(storage::FUNCTION, u32_ty);
    let var = ctx.b.add_local_var(ptr_u32);
    let c0 = ctx.b.const_u32(0);
    ctx.b.emit(ctx.entry, op::STORE, &[var, c0]);
    for (addr, pred_blk) in incoming {
        ctx.b.emit(pred_blk, op::STORE, &[var, addr]);
    }
    let val = ctx.b.emit_res_front(join, op::LOAD, u32_ty, &[var]);
    Ok((root, val))
}

pub(super) fn lane_heap_index(ctx: &mut LowerCtx<'_>, src: &Source, sampler: bool) -> Result<SpvId, Why> {
    match src {
        Source::Loaded { load, first } => heap_index(ctx, *load, *first, sampler),
        Source::Fetched { load, first } => fetched_index(ctx, *load, *first, sampler),
        Source::Lanes { mask, args } | Source::Select { scc: mask, args } => {
            let [a, b] = &args[..] else {
                return Err("a descriptor chosen per lane");
            };
            let cond = if matches!(src, Source::Lanes { .. }) {
                let &m = ctx
                    .st
                    .masks
                    .get(mask)
                    .ok_or("a descriptor chosen per lane by an untracked mask")?;
                ctx.eval_bool(m)
            } else {
                ctx.bool_of(*mask)?
            };
            let set = lane_heap_index(ctx, a, sampler)?;
            let clear = lane_heap_index(ctx, b, sampler)?;
            let u32_ty = ctx.b.ty_u32();
            Ok(ctx
                .b
                .emit_res(ctx.cur, op::SELECT, u32_ty, &[cond, set, clear]))
        }
        Source::LanePhi { block, args } => {
            let (root, addr) = lane_phi_addr(ctx, *block, args, 8)?;
            Ok(heap_slot(ctx, root, addr, sampler))
        }
        _ => Err("a per-lane descriptor from neither a heap load nor a choice of them"),
    }
}

pub(super) fn lane_phi_addr(
    ctx: &mut LowerCtx<'_>,
    block: usize,
    args: &[Option<Source>],
    depth: u32,
) -> Result<(RootType, SpvId), Why> {
    const WHY: Why = "a per-lane descriptor chosen by control flow";
    let join = ctx.block_map[block].ok_or(WHY)?;
    let preds = ctx.p.blocks[block].preds.clone();
    let mut incoming = Vec::new();
    let mut common_root: Option<RootType> = None;
    for (&q, arg) in preds.iter().zip(args) {
        if ctx.block_map[q].is_none() {
            continue;
        }
        let pred_blk = ctx.tail_map[q].or(ctx.block_map[q]).ok_or(WHY)?;
        let addr = match arg {
            Some(Source::Loaded { load, first }) => {
                let saved = ctx.cur();
                ctx.set_cur(pred_blk);
                let res = load_addr_and_root(ctx, *load, *first);
                ctx.set_cur(saved);
                let (r, a) = res?;
                common_root = Some(r);
                a
            }
            Some(Source::Fetched { load, first }) => {
                let saved = ctx.cur();
                ctx.set_cur(pred_blk);
                let res = fetched_addr_and_root(ctx, *load, *first);
                ctx.set_cur(saved);
                let (r, a) = res?;
                common_root = Some(r);
                a
            }
            Some(Source::LanePhi {
                block: inner,
                args: inner_args,
            }) if depth > 0 => {
                let (r, a) = lane_phi_addr(ctx, *inner, inner_args, depth - 1)?;
                common_root = Some(r);
                a
            }
            None => ctx.b.const_u32(0),
            _ => return Err(WHY),
        };
        incoming.push((addr, pred_blk));
    }
    let root = common_root.ok_or(WHY)?;
    let u32_ty = ctx.b.ty_u32();
    let ptr_u32 = ctx.b.ty_ptr(storage::FUNCTION, u32_ty);
    let var = ctx.b.add_local_var(ptr_u32);
    let c0 = ctx.b.const_u32(0);
    ctx.b.emit(ctx.entry, op::STORE, &[var, c0]);
    for (addr, pred_blk) in incoming {
        ctx.b.emit(pred_blk, op::STORE, &[var, addr]);
    }
    let val = ctx.b.emit_res_front(join, op::LOAD, u32_ty, &[var]);
    Ok((root, val))
}

pub(super) fn slot_stride_with_index(
    ctx: &mut LowerCtx<'_>,
    src: &Source,
) -> Result<Option<(SpvId, SpvId)>, Why> {
    let Source::Loaded { load, first } = src else {
        return Ok(None);
    };
    let is_heap = ctx
        .scalar
        .get(load)
        .and_then(|a| ctx.native.layout.get(a.param))
        .is_some_and(|p| p.root == RootType::ResourceHeap);
    if !is_heap {
        return Ok(None);
    }
    note_layer_srv(ctx, SLOT_STRIDES);
    let slot = heap_index(ctx, *load, *first, false)?;
    let clamped = emit_umin_u32_c(ctx, slot, SLOT_STRIDES_COUNT - 1);
    let byte = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, clamped, 2);
    let (addr, size) = ctx.bda_global(GLOBAL_OFF_STRIDES);
    Ok(Some((slot, ctx.load_bda_u32_checked(addr, size, byte, true))))
}

pub(super) fn view_shift(ctx: &mut LowerCtx<'_>, src: &Source) -> Result<Option<SpvId>, Why> {
    let index = match src {
        Source::Built { .. } | Source::Constant(_) => return Ok(None),
        Source::Loaded { load, first } => heap_index(ctx, *load, *first, false)?,
        Source::Phi { block, args } => descriptor_phi(ctx, *block, args, false, 8)?,
        Source::Select { scc, args } => select_index(ctx, *scc, args, false)?,
        Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
            lane_heap_index(ctx, src, false)?
        }
    };
    if !through_tables(ctx, src, false) {
        return Ok(Some(shift_at(ctx, index)));
    }
    let (is_in, _, offset) = in_heap(ctx, index);
    let sh = shift_at(ctx, index);
    let u32_ty = ctx.b.ty_u32();
    Ok(Some(ctx.b.emit_res(
        ctx.cur,
        op::SELECT,
        u32_ty,
        &[is_in, offset, sh],
    )))
}

pub(super) fn shift_at(ctx: &mut LowerCtx<'_>, index: SpvId) -> SpvId {
    note_layer_srv(ctx, SLOT_SHIFTS);
    let clamped = emit_umin_u32_c(ctx, index, SLOT_STRIDES_COUNT - 1);
    let byte = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, clamped, 2);
    let (addr, size) = ctx.bda_global(GLOBAL_OFF_SHIFTS);
    ctx.load_bda_u32_checked(addr, size, byte, true)
}

pub(super) fn shifted_offset(ctx: &mut LowerCtx<'_>, off: SpvId, shift: SpvId) -> SpvId {
    let biased = emit_u32_bin(ctx, op::I_ADD, off, shift);
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let wrapped = ctx
        .b
        .emit_res(ctx.cur, op::U_LESS_THAN, bool_ty, &[biased, shift]);
    let oob = ctx.b.const_u32(RAW_OFFSET_CLAMP);
    ctx.b
        .emit_res(ctx.cur, op::SELECT, u32_ty, &[wrapped, oob, biased])
}

pub(super) fn built_offset(ctx: &mut LowerCtx<'_>, src: &Source) -> Result<(u32, Option<SpvId>), Why> {
    match src {
        Source::Built { address, .. } => {
            let mut x = match address.dynamic {
                Some(v) => Some(ctx.u32_of(v)?),
                None => None,
            };
            if let Some(bias) = root_bias(ctx, address.param) {
                x = Some(match x {
                    Some(d) => emit_u32_bin(ctx, op::I_ADD, d, bias),
                    None => bias,
                });
            }
            Ok((address.offset, x))
        }
        _ => Ok((0, None)),
    }
}

pub(super) fn root_bias(ctx: &mut LowerCtx<'_>, param: usize) -> Option<SpvId> {
    let rp = *ctx.native.layout.get(param)?;
    if rp.root != RootType::Descriptor {
        return None;
    }
    let kind = ctx
        .native
        .used
        .iter()
        .find(|u| u.user_data == rp.user_data)
        .map(|u| u.kind);
    let biased = match kind {
        Some(ResourceType::Uav) => true,
        Some(ResourceType::Srv) => crate::spill::is_spilled(ctx.native),
        _ => false,
    };
    biased.then(|| ctx.host_word(RootType::Other(USER_VIEW_BIAS), rp.slot, 0))
}

pub(super) fn used_kind<'a>(ctx: &LowerCtx<'a>, src: &Source) -> Option<&'a UsedResource> {
    if let Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } = src
    {
        return used_kind(ctx, args.first()?);
    }
    if let Source::LanePhi { args, .. } = src {
        return args.iter().flatten().find_map(|a| used_kind(ctx, a));
    }
    if let Source::Built { address, .. } = src {
        let rp = ctx.native.layout.get(address.param)?;
        return ctx
            .native
            .used
            .iter()
            .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data);
    }
    let (Source::Loaded { load, first } | Source::Fetched { load, first }) = src else {
        return None;
    };
    let a = ctx.scalar.get(load)?;
    let rp = ctx.native.layout.get(a.param)?;
    if rp.root != RootType::Table {
        return None;
    }
    let dword = (a.offset / 4) + u32::from(*first);
    ctx.native
        .used
        .iter()
        .filter(|u| {
            u.root == RootType::Table
                && u.user_data == rp.user_data
                && u.table_offset_dwords <= dword
        })
        .max_by_key(|u| u.table_offset_dwords)
}

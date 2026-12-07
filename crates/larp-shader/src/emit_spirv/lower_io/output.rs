use super::*;

pub(super) fn f16_half_to_f32(ctx: &mut LowerCtx<'_>, bits: SpvId, high: bool) -> SpvId {
    let v2 = ctx.b.ty_vec(ScalarTy::F32, 2);
    let f32_ty = ctx.b.ty_f32();
    let unpacked = ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::UNPACK_HALF2X16, v2, &[bits]);
    let comp = u32::from(high);
    ctx.b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[unpacked, comp])
}

pub(super) fn merge_low_half(ctx: &mut LowerCtx<'_>, inst: &Inst, reg: u8, lo: SpvId) -> SpvId {
    let u32_ty = ctx.b.ty_u32();
    let old = inst
        .read(Reg::V(reg))
        .and_then(|o| ctx.u32_of(o).ok())
        .unwrap_or_else(|| ctx.b.const_u32(0));
    let hi_mask = ctx.b.const_u32(0xFFFF_0000);
    let lo_mask = ctx.b.const_u32(0xFFFF);
    let old_hi = ctx
        .b
        .emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[old, hi_mask]);
    let lo_clamped = ctx
        .b
        .emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[lo, lo_mask]);
    ctx.b
        .emit_res(ctx.cur, op::BITWISE_OR, u32_ty, &[old_hi, lo_clamped])
}

pub(super) fn store_output_vector(
    ctx: &mut LowerCtx<'_>,
    id: usize,
    bits: &[SpvId],
) -> Result<(), &'static str> {
    let &var = ctx
        .io_output_vars
        .get(&id)
        .ok_or("an undeclared output variable")?;
    let e = &ctx.outputs[id];
    let scalar = if e.kind == 3 {
        ScalarTy::F32
    } else {
        sig_scalar_ty(e.comp)
    };
    let typed: Vec<SpvId> = bits
        .iter()
        .map(|&b| match scalar {
            ScalarTy::F32 => ctx.as_f32(b),
            ScalarTy::I32 => ctx.as_i32(b),
            _ => b,
        })
        .collect();
    let vec_ty = ctx.b.ty_vec(scalar, bits.len() as u8);
    let vec_val = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec_ty, &typed);
    ctx.b.emit(ctx.cur, op::STORE, &[var, vec_val]);
    Ok(())
}

pub(super) fn store_output_channel(
    ctx: &mut LowerCtx<'_>,
    id: usize,
    col: u8,
    bits: SpvId,
) -> Result<(), &'static str> {
    let &var = ctx
        .io_output_vars
        .get(&id)
        .ok_or("an undeclared output variable")?;
    let e = &ctx.outputs[id];
    let kind = e.kind;
    let comp = e.comp;
    let cols = e.cols;

    if kind == 14 {
        let u32_ty = ctx.b.ty_u32();
        let ptr_u32 = ctx.b.ty_ptr(storage::OUTPUT, u32_ty);
        let c0 = ctx.b.const_u32(0);
        let ptr = ctx
            .b
            .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_u32, &[var, c0]);
        ctx.b.emit(ctx.cur, op::STORE, &[ptr, bits]);
        return Ok(());
    }
    if matches!(kind, 17 | 18 | 19) {
        let f = ctx.as_f32(bits);
        ctx.b.emit(ctx.cur, op::STORE, &[var, f]);
        return Ok(());
    }
    if kind == 20 {
        ctx.b.emit(ctx.cur, op::STORE, &[var, bits]);
        return Ok(());
    }
    if matches!(kind, 4 | 5) {
        let iv = ctx.as_i32(bits);
        ctx.b.emit(ctx.cur, op::STORE, &[var, iv]);
        return Ok(());
    }
    if matches!(kind, 6 | 7) {
        return store_clip_cull_channel(ctx, id, col, bits);
    }

    let scalar = if kind == 3 {
        ScalarTy::F32
    } else {
        sig_scalar_ty(comp)
    };
    let typed = match scalar {
        ScalarTy::F32 => ctx.as_f32(bits),
        ScalarTy::I32 => ctx.as_i32(bits),
        _ => bits,
    };
    if cols <= 1 && kind != 3 {
        ctx.b.emit(ctx.cur, op::STORE, &[var, typed]);
    } else {
        let scalar_ty = ctx.b.ty(TypeKey::Scalar(scalar));
        let ptr_scalar = ctx.b.ty_ptr(storage::OUTPUT, scalar_ty);
        let ci = ctx.b.const_u32(u32::from(col));
        let ptr = ctx
            .b
            .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_scalar, &[var, ci]);
        ctx.b.emit(ctx.cur, op::STORE, &[ptr, typed]);
    }
    Ok(())
}

pub(super) fn store_clip_cull_channel(
    ctx: &mut LowerCtx<'_>,
    id: usize,
    col: u8,
    bits: SpvId,
) -> Result<(), &'static str> {
    let kind = ctx.outputs[id].kind;
    let target_index = ctx.outputs[id].index;
    let builtin_id = if kind == 6 {
        builtin::CLIP_DISTANCE
    } else {
        builtin::CULL_DISTANCE
    };
    let &var = ctx
        .builtin_vars
        .get(&(storage::OUTPUT, builtin_id))
        .ok_or("undeclared clip/cull distance builtin")?;
    let base: u32 = ctx
        .outputs
        .iter()
        .filter(|o| o.kind == kind && o.index < target_index)
        .map(|o| u32::from(o.cols))
        .sum();
    let f32_ty = ctx.b.ty_f32();
    let ptr_f32 = ctx.b.ty_ptr(storage::OUTPUT, f32_ty);
    let idx = ctx.b.const_u32(base + u32::from(col));
    let ptr = ctx
        .b
        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_f32, &[var, idx]);
    let f = ctx.as_f32(bits);
    ctx.b.emit(ctx.cur, op::STORE, &[ptr, f]);
    Ok(())
}

pub(super) fn resolve_packed_input(
    elements: &[SigElement],
    packs: &[(u8, Option<u8>)],
    pack2: bool,
    row: u8,
    h: u8,
) -> Option<(u8, u8)> {
    if pack2 {
        packed_half(elements, packs, row, h)
    } else {
        h.is_multiple_of(2).then_some((row, h / 2))
    }
}


pub(super) fn packed_layout(elements: &[SigElement], packs: &[(u8, Option<u8>)]) -> PackedLayout {
    let of_row = |r: u8| {
        let mut of: Vec<&SigElement> = elements
            .iter()
            .filter(|e| e.row == Some(u32::from(r)))
            .collect();
        of.sort_by_key(|e| e.col);
        of
    };
    let mut packs = packs.to_vec();
    packs.sort_unstable();
    packs.dedup_by_key(|p| p.0);
    let mut layout: Vec<(u8, u8, Vec<(u8, u8, u8, u8)>)> = Vec::new();
    let mut behind = Vec::new();
    for &(a, b) in &packs {
        let mut placed = Vec::new();
        let mut at = 0u8;
        if !of_row(a).is_empty() {
            for r in [Some(a), b].into_iter().flatten() {
                let of = of_row(r);
                let Some((lead, more)) = of.split_first() else {
                    continue;
                };
                placed.push((at, r, lead.col, lead.cols));
                at += lead.cols.div_ceil(2);
                behind.extend(more.iter().map(|e| (r, e.col, e.cols)));
            }
        }
        layout.push((a, at, placed));
    }
    behind.sort_unstable();
    for (r, col, cols) in behind {
        let need = cols.div_ceil(2);
        if let Some(p) = layout.iter_mut().find(|p| p.1 + need <= 4) {
            p.2.push((p.1, r, col, cols));
            p.1 += need;
        }
    }
    layout.into_iter().map(|(a, _, of)| (a, of)).collect()
}

pub(in crate::emit_spirv) fn packed_half(
    elements: &[SigElement],
    packs: &[(u8, Option<u8>)],
    a: u8,
    h: u8,
) -> Option<(u8, u8)> {
    let layout = packed_layout(elements, packs);
    let (_, of) = layout.iter().find(|p| p.0 == a)?;
    of.iter().find_map(|&(dword, row, col, cols)| {
        let k = h.checked_sub(2 * dword)?;
        (k < cols).then_some((row, col + k))
    })
}

pub(super) fn input_packs(io: &StageIo, inputs: &[SigElement]) -> Vec<(u8, Option<u8>)> {
    let StageIo::Ps {
        inputs: entries, ..
    } = io
    else {
        return Vec::new();
    };
    let partners = half_input_partners(io, inputs);
    entries
        .iter()
        .filter(|i| i.fp16 && i.pack2)
        .map(|i| {
            let b = if i.row2 != i.row {
                Some(i.row2)
            } else {
                partners.get(&i.row).copied()
            };
            (i.row, b)
        })
        .collect()
}

pub(super) fn half_input_partners(io: &StageIo, inputs: &[SigElement]) -> HashMap<u8, u8> {
    let StageIo::Ps {
        inputs: entries, ..
    } = io
    else {
        return HashMap::new();
    };
    let packed = || entries.iter().filter(|i| i.fp16 && i.pack2);
    let mut free: Vec<u8> = inputs
        .iter()
        .filter(|e| e.half && e.kind == 0)
        .filter_map(|e| u8::try_from(e.row?).ok())
        .filter(|&r| !entries.iter().any(|i| i.row == r))
        .filter(|&r| !packed().any(|i| i.row2 != i.row && i.row2 == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut missing: Vec<_> = packed().filter(|i| i.row2 == i.row).collect();
    missing.sort_by_key(|i| i.row);
    let mut partners = HashMap::new();
    for i in missing {
        if let Some(k) = free.iter().position(|&r| r > i.row) {
            partners.insert(i.row, free.remove(k));
        }
    }
    partners
}

pub(in crate::emit_spirv) fn half_outputs(io: &StageIo, outputs: &[SigElement]) -> HashMap<u8, (bool, Option<u8>)> {
    let entries = match io {
        StageIo::Vs { outputs, .. } => outputs,
        StageIo::Ms(ms) => &ms.outputs,
        _ => return HashMap::new(),
    };
    let per_vertex = || entries.iter().filter(|o| o.param & 0x80 == 0);
    let mut free: Vec<u8> = outputs
        .iter()
        .filter(|e| e.half && e.kind == 0)
        .filter_map(|e| u8::try_from(e.row?).ok())
        .filter(|&r| !per_vertex().any(|o| o.row == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut halves: Vec<_> = per_vertex().filter(|o| o.fp16).collect();
    halves.sort_by_key(|o| o.row);
    halves
        .into_iter()
        .map(|o| {
            let b = o
                .pack2
                .then(|| free.iter().position(|&r| r > o.row))
                .flatten();
            (o.row, (o.pack2, b.map(|i| free.remove(i))))
        })
        .collect()
}

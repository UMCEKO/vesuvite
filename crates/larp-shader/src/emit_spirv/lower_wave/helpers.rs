use super::*;

pub(in crate::emit_spirv) fn console_lane_in(ctx: &mut LowerCtx<'_>, at: BlockId) -> SpvId {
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

pub(super) fn exchange_pair(ctx: &mut LowerCtx<'_>, slot: u32) -> SpvId {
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

pub(in crate::emit_spirv) fn is_split_exchange(ctx: &LowerCtx<'_>) -> bool {
    ctx.exchange.as_ref().is_some_and(|e| !e.1)
}

pub(in crate::emit_spirv) fn all_lanes(ctx: &LowerCtx<'_>, ir_block: usize) -> bool {
    match &ctx.exchange {
        Some((_, _, all)) => all.get(ir_block).copied().unwrap_or(false),
        None => true,
    }
}

pub(super) fn guard_bool(ctx: &LowerCtx<'_>, ir_b: usize, inst_idx: usize) -> Option<Bool> {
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

pub(super) fn is_in_section(ctx: &LowerCtx<'_>, ir_b: usize, inst_idx: usize) -> bool {
    ctx.sections
        .get(&ir_b)
        .is_some_and(|m| m.iter().any(|(&s, sec)| inst_idx >= s && inst_idx < sec.end))
}

pub(super) fn blocks_lookahead(q: &Inst, stop_on_exec: bool) -> bool {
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

pub(super) fn try_existing_u32(ctx: &mut LowerCtx<'_>, v: Value) -> Option<SpvId> {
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

pub(super) fn try_existing_operand(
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

pub(super) fn cur_guard(ctx: &mut LowerCtx<'_>) -> Option<SpvId> {
    let cond = guard_bool(ctx, ctx.cur_ir, ctx.cur_inst)?;
    Some(ctx.eval_bool(cond))
}

pub(super) fn combine_guard(ctx: &mut LowerCtx<'_>, a: Option<SpvId>, b: Option<SpvId>) -> Option<SpvId> {
    match (a, b) {
        (Some(x), Some(y)) => {
            let bool_ty = ctx.b.ty_bool();
            Some(ctx.b.emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[x, y]))
        }
        (x, y) => x.or(y),
    }
}

pub(super) fn read_operand(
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

pub(super) fn implicit_derivatives(name: &str) -> bool {
    matches!(
        name,
        "image_sample"
            | "image_sample_o"
            | "image_sample_cl"
            | "image_sample_b"
            | "image_sample_b_cl"
    )
}

pub(super) fn quad_swizzle(offset: u32) -> bool {
    offset & 0x8000 != 0
        || (offset & 0x1C == 0x1C && offset & 0x380 == 0 && ((offset >> 10) & 0x1F) < 4)
}

pub(super) fn reads_mask_as_data(st: &Structured, i: &Inst) -> bool {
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

pub(super) fn readfirstlane_elided(ctx: &LowerCtx<'_>, ir_b: usize, inst_idx: usize, inst: &Inst) -> bool {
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

pub(super) fn prune_made(p: &crate::ir::Program, mut made: dxil_lower::Made) -> dxil_lower::Made {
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

pub(super) fn lane_constant_masks(st: &Structured) -> bool {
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

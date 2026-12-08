use super::*;

pub(super) fn merge_structured_blocks(
    b: &mut SpvBuilder,
    entry: BlockId,
    active_blocks: &mut Vec<BlockId>,
    t: &mut OptTables,
) -> bool {
    let mut any_merged = false;
    let mut any_phi_aliased = false;
    loop {
        let mut preds: HashMap<BlockId, Vec<BlockId>> = HashMap::with_capacity(active_blocks.len());
        let mut protected: HashSet<BlockId> = HashSet::new();
        let mut cont_targets: HashSet<BlockId> = HashSet::new();
        protected.insert(entry);
        for &blk_id in active_blocks.iter() {
            let Some(blk) = b.blocks.get(&blk_id) else {
                continue;
            };
            if let Some(ref merge) = blk.merge
                && !merge.is_empty()
            {
                let mopc = (merge[0] & 0xFFFF) as u16;
                if mopc == op::SELECTION_MERGE && merge.len() >= 2 {
                    protected.insert(merge[1]);
                } else if mopc == op::LOOP_MERGE && merge.len() >= 3 {
                    protected.insert(merge[1]);
                    protected.insert(merge[2]);
                    cont_targets.insert(merge[2]);
                }
            }
            if let Some(ref term) = blk.term {
                for s in term_succs(term) {
                    let ps = preds.entry(s).or_default();
                    if !ps.contains(&blk_id) {
                        ps.push(blk_id);
                    }
                }
            }
        }

        let mut merged_away: HashSet<BlockId> = HashSet::new();
        let mut sweep_merged = false;
        for idx in 0..active_blocks.len() {
            let a_id = active_blocks[idx];
            if merged_away.contains(&a_id) {
                continue;
            }
            loop {
                let b_id = match b.blocks.get(&a_id) {
                    Some(a_blk) if a_blk.merge.is_none() => match a_blk.term.as_deref() {
                        Some(term)
                            if term.len() >= 2 && (term[0] & 0xFFFF) as u16 == op::BRANCH =>
                        {
                            term[1]
                        }
                        _ => break,
                    },
                    _ => break,
                };
                if b_id == a_id
                    || protected.contains(&b_id)
                    || merged_away.contains(&b_id)
                    || !preds
                        .get(&b_id)
                        .is_some_and(|ps| ps.len() == 1 && ps[0] == a_id)
                {
                    break;
                }
                let mut phi_repls: Vec<(SpvId, SpvId)> = Vec::new();
                let can_merge = match b.blocks.get(&b_id) {
                    Some(b_blk) => {
                        let b_is_loop = b_blk.merge.as_ref().is_some_and(|m| {
                            !m.is_empty() && (m[0] & 0xFFFF) as u16 == op::LOOP_MERGE
                        });
                        if b_is_loop || (cont_targets.contains(&a_id) && b_blk.merge.is_some()) {
                            false
                        } else {
                            let mut phis_ok = true;
                            for phi in &b_blk.phis {
                                if (phi.id as usize) >= t.val_ty.len()
                                    || t.is_decorated[phi.id as usize]
                                    || phi.incoming.is_empty()
                                {
                                    phis_ok = false;
                                    break;
                                }
                                let mut first_val: Option<SpvId> = None;
                                for &(val, pred) in &phi.incoming {
                                    if pred != a_id {
                                        phis_ok = false;
                                        break;
                                    }
                                    let rv = resolve(&mut t.alias, val);
                                    if rv == phi.id {
                                        phis_ok = false;
                                        break;
                                    }
                                    match first_val {
                                        None => first_val = Some(rv),
                                        Some(prev) if prev == rv => {}
                                        Some(_) => {
                                            phis_ok = false;
                                            break;
                                        }
                                    }
                                }
                                if !phis_ok {
                                    break;
                                }
                                let Some(v0) = first_val else {
                                    phis_ok = false;
                                    break;
                                };
                                if (v0 as usize) >= t.val_ty.len()
                                    || t.val_ty[v0 as usize] != phi.res_ty
                                {
                                    phis_ok = false;
                                    break;
                                }
                                phi_repls.push((phi.id, v0));
                            }
                            phis_ok
                        }
                    }
                    None => false,
                };
                if !can_merge {
                    break;
                }

                let Some(b_blk) = b.blocks.remove(&b_id) else {
                    break;
                };
                merged_away.insert(b_id);
                for (pid, v0) in phi_repls {
                    t.alias[pid as usize] = v0;
                    t.removed[pid as usize] = true;
                    any_phi_aliased = true;
                }
                let b_succs = b_blk
                    .term
                    .as_deref()
                    .map(term_succs)
                    .unwrap_or_default();
                if let Some(a_blk) = b.blocks.get_mut(&a_id) {
                    a_blk.insts.extend_from_slice(&b_blk.insts);
                    a_blk.merge = b_blk.merge;
                    a_blk.term = b_blk.term;
                    a_blk.succs = b_blk.succs;
                }
                for s in b_succs {
                    if let Some(s_blk) = b.blocks.get_mut(&s) {
                        for phi in &mut s_blk.phis {
                            for (_, pred) in &mut phi.incoming {
                                if *pred == b_id {
                                    *pred = a_id;
                                }
                            }
                        }
                    }
                    if let Some(ps) = preds.get_mut(&s) {
                        for p in ps.iter_mut() {
                            if *p == b_id {
                                *p = a_id;
                            }
                        }
                    }
                }
                any_merged = true;
                sweep_merged = true;
            }
        }
        if !merged_away.is_empty() {
            active_blocks.retain(|id| !merged_away.contains(id));
        }
        if !sweep_merged {
            break;
        }
    }
    if any_phi_aliased {
        resolve_all_uses(b, active_blocks, t);
    }
    any_merged
}

pub(super) fn prune_unreachable(
    b: &mut SpvBuilder,
    entry: BlockId,
    active_blocks: &mut Vec<BlockId>,
    t: &mut OptTables,
) {
    let mut reachable: HashSet<BlockId> = HashSet::new();
    let mut queue: VecDeque<BlockId> = VecDeque::new();
    reachable.insert(entry);
    queue.push_back(entry);
    while let Some(u) = queue.pop_front() {
        let Some(blk) = b.blocks.get(&u) else {
            continue;
        };
        if let Some(ref merge) = blk.merge
            && !merge.is_empty()
        {
            let mopc = (merge[0] & 0xFFFF) as u16;
            if mopc == op::SELECTION_MERGE && merge.len() >= 2 {
                if reachable.insert(merge[1]) {
                    queue.push_back(merge[1]);
                }
            } else if mopc == op::LOOP_MERGE && merge.len() >= 3 {
                if reachable.insert(merge[1]) {
                    queue.push_back(merge[1]);
                }
                if reachable.insert(merge[2]) {
                    queue.push_back(merge[2]);
                }
            }
        }
        if let Some(ref term) = blk.term {
            for s in term_succs(term) {
                if reachable.insert(s) {
                    queue.push_back(s);
                }
            }
        }
    }

    let mut preds_of: HashMap<BlockId, HashSet<BlockId>> = HashMap::new();
    let mut next_active = Vec::with_capacity(active_blocks.len());
    for &blk_id in active_blocks.iter() {
        if !reachable.contains(&blk_id) {
            if let Some(dead) = b.blocks.remove(&blk_id) {
                for phi in &dead.phis {
                    if (phi.id as usize) < t.removed.len() {
                        t.removed[phi.id as usize] = true;
                    }
                }
                let mut p = 0usize;
                while p < dead.insts.len() {
                    let len = (dead.insts[p] >> 16) as usize;
                    let opc = (dead.insts[p] & 0xFFFF) as u16;
                    if len == 0 || p + len > dead.insts.len() {
                        break;
                    }
                    if !is_void_op(opc) && len >= 3 {
                        let id = dead.insts[p + 2] as usize;
                        if id < t.removed.len() {
                            t.removed[id] = true;
                        }
                    }
                    p += len;
                }
            }
            continue;
        }
        next_active.push(blk_id);
        if let Some(blk) = b.blocks.get(&blk_id)
            && let Some(ref term) = blk.term
        {
            for s in term_succs(term) {
                preds_of.entry(s).or_default().insert(blk_id);
            }
        }
    }
    *active_blocks = next_active;

    // Drop OpLoopMerge when its continue target became unreachable (0 back-edges).
    for &blk_id in active_blocks.iter() {
        let drop_loop = b.blocks.get(&blk_id).is_some_and(|blk| {
            blk.merge.as_ref().is_some_and(|m| {
                m.len() >= 3
                    && (m[0] & 0xFFFF) as u16 == op::LOOP_MERGE
                    && preds_of.get(&m[2]).is_none_or(|ps| ps.is_empty())
            })
        });
        if drop_loop && let Some(blk) = b.blocks.get_mut(&blk_id) {
            blk.merge = None;
        }
    }

    for &blk_id in active_blocks.iter() {
        if blk_id == entry {
            continue;
        }
        let Some(blk) = b.blocks.get_mut(&blk_id) else {
            continue;
        };
        let valid_preds = preds_of.get(&blk_id);
        if valid_preds.is_none_or(|ps| ps.is_empty()) {
            // Merge target kept only for a surviving OpSelectionMerge/OpLoopMerge.
            for phi in std::mem::take(&mut blk.phis) {
                if (phi.id as usize) < t.removed.len() {
                    t.removed[phi.id as usize] = true;
                }
            }
            blk.insts.clear();
            blk.merge = None;
            blk.term = Some(vec![(1u32 << 16) | u32::from(op::UNREACHABLE)]);
            blk.succs.clear();
        } else if let Some(ps) = valid_preds {
            for phi in &mut blk.phis {
                phi.incoming.retain(|&(_, pred)| ps.contains(&pred));
            }
        }
    }
}

fn find_root(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let up = parent[parent[x as usize] as usize];
        parent[x as usize] = up;
        x = up;
    }
    x
}

fn union_cands(parent: &mut [u32], a: u32, c: u32) {
    let (ra, rc) = (find_root(parent, a), find_root(parent, c));
    if ra != rc {
        parent[ra.max(rc) as usize] = ra.min(rc);
    }
}

pub(super) fn retype_bitcast_phis_and_selects(
    b: &mut SpvBuilder,
    active_blocks: &[BlockId],
    t: &mut OptTables,
) -> bool {
    let mut u32_ty: SpvId = 0;
    let mut f32_ty: SpvId = 0;
    let mut off = 0usize;
    while off < b.globals.len() {
        let len = (b.globals[off] >> 16) as usize;
        let opc = (b.globals[off] & 0xFFFF) as u16;
        if len == 0 || off + len > b.globals.len() {
            break;
        }
        if opc == op::TYPE_INT && len >= 4 && b.globals[off + 2] == 32 && b.globals[off + 3] == 0 {
            u32_ty = b.globals[off + 1];
        } else if opc == op::TYPE_FLOAT && len >= 3 && b.globals[off + 2] == 32 {
            f32_ty = b.globals[off + 1];
        }
        off += len;
    }
    if u32_ty == 0 || f32_ty == 0 || b.ty_u32() != u32_ty || b.ty_f32() != f32_ty {
        return false;
    }
    let mut undef_u32: Vec<SpvId> = Vec::new();
    off = 0;
    while off < b.globals.len() {
        let len = (b.globals[off] >> 16) as usize;
        if len == 0 || off + len > b.globals.len() {
            break;
        }
        if (b.globals[off] & 0xFFFF) as u16 == op::UNDEF && len >= 3 && b.globals[off + 1] == u32_ty
        {
            undef_u32.push(b.globals[off + 2]);
        }
        off += len;
    }

    t.ensure_len(b.next_id as usize);
    let n_ids = t.val_ty.len();
    let mut cand_of: Vec<u32> = vec![u32::MAX; n_ids];
    let mut cands: Vec<(SpvId, BlockId)> = Vec::new();
    let mut to_u32_bitcasts: Vec<(SpvId, SpvId)> = Vec::new();
    for &blk_id in active_blocks {
        let Some(blk) = b.blocks.get_mut(&blk_id) else {
            continue;
        };
        for phi in &mut blk.phis {
            for (val, _) in &mut phi.incoming {
                *val = resolve(&mut t.alias, *val);
            }
            let id = phi.id as usize;
            if id < n_ids {
                t.val_ty[id] = phi.res_ty;
                if phi.res_ty == u32_ty && !t.is_decorated[id] {
                    cand_of[id] = cands.len() as u32;
                    cands.push((phi.id, blk_id));
                }
            }
        }
        let mut p = 0usize;
        while p < blk.insts.len() {
            let len = (blk.insts[p] >> 16) as usize;
            let opc = (blk.insts[p] & 0xFFFF) as u16;
            if len == 0 || p + len > blk.insts.len() {
                break;
            }
            for_each_id_operand(opc, len, |k| {
                blk.insts[p + k] = resolve(&mut t.alias, blk.insts[p + k]);
            });
            if !is_void_op(opc) && len >= 3 && (blk.insts[p + 2] as usize) < n_ids {
                let (ty, id) = (blk.insts[p + 1], blk.insts[p + 2]);
                t.val_ty[id as usize] = ty;
                if opc == op::SELECT && len == 6 && ty == u32_ty && !t.is_decorated[id as usize] {
                    cand_of[id as usize] = cands.len() as u32;
                    cands.push((id, blk_id));
                } else if opc == op::BITCAST && len == 4 && ty == u32_ty {
                    to_u32_bitcasts.push((id, blk.insts[p + 3]));
                }
            }
            p += len;
        }
        if let Some(ref mut term) = blk.term
            && term.len() > 1
            && matches!(
                (term[0] & 0xFFFF) as u16,
                op::BRANCH_CONDITIONAL | op::SWITCH | op::RETURN_VALUE
            )
        {
            term[1] = resolve(&mut t.alias, term[1]);
        }
    }
    if cands.is_empty() {
        return false;
    }
    let mut f32_src: Vec<SpvId> = vec![0; n_ids];
    for &(id, src) in &to_u32_bitcasts {
        if (src as usize) < n_ids && t.val_ty[src as usize] == f32_ty {
            f32_src[id as usize] = src;
        }
    }
    let is_nan = |bits: u32| bits & 0x7f80_0000 == 0x7f80_0000 && bits & 0x007f_ffff != 0;
    let input_ok = |x: SpvId| -> bool {
        let xi = x as usize;
        xi < n_ids
            && (f32_src[xi] != 0
                || (t.val_ty[xi] == u32_ty && t.const_u32[xi].is_some_and(|bits| !is_nan(bits)))
                || undef_u32.contains(&x))
    };

    let mut parent: Vec<u32> = (0..cands.len() as u32).collect();
    let mut bad: Vec<bool> = vec![false; cands.len()];
    let mut out_bitcasts: Vec<(SpvId, SpvId)> = Vec::new();
    let cand_at =
        |x: SpvId| -> Option<u32> { cand_of.get(x as usize).copied().filter(|&c| c != u32::MAX) };
    for &blk_id in active_blocks {
        let Some(blk) = b.blocks.get(&blk_id) else {
            continue;
        };
        for phi in &blk.phis {
            let owner = cand_at(phi.id);
            for &(val, _) in &phi.incoming {
                match (owner, cand_at(val)) {
                    (Some(o), Some(c)) => union_cands(&mut parent, o, c),
                    (Some(o), None) => bad[o as usize] |= !input_ok(val),
                    (None, Some(c)) => bad[c as usize] = true,
                    (None, None) => {}
                }
            }
        }
        let mut p = 0usize;
        while p < blk.insts.len() {
            let len = (blk.insts[p] >> 16) as usize;
            let opc = (blk.insts[p] & 0xFFFF) as u16;
            if len == 0 || p + len > blk.insts.len() {
                break;
            }
            let inst = &blk.insts[p..p + len];
            let owner = if opc == op::SELECT && len == 6 {
                cand_at(inst[2])
            } else {
                None
            };
            let out_bc = opc == op::BITCAST
                && len == 4
                && inst[1] == f32_ty
                && !t
                    .is_decorated
                    .get(inst[2] as usize)
                    .copied()
                    .unwrap_or(true);
            for_each_id_operand(opc, len, |k| {
                let x = inst[k];
                match (owner, cand_at(x)) {
                    (Some(o), Some(c)) if k >= 4 => union_cands(&mut parent, o, c),
                    (Some(o), None) if k >= 4 => bad[o as usize] |= !input_ok(x),
                    (_, Some(_)) if out_bc => out_bitcasts.push((inst[2], x)),
                    (_, Some(c)) => bad[c as usize] = true,
                    _ => {}
                }
            });
            p += len;
        }
        if let Some(ref term) = blk.term
            && term.len() > 1
            && matches!(
                (term[0] & 0xFFFF) as u16,
                op::BRANCH_CONDITIONAL | op::SWITCH | op::RETURN_VALUE
            )
            && let Some(c) = cand_at(term[1])
        {
            bad[c as usize] = true;
        }
    }

    let mut root_bad: Vec<bool> = vec![false; cands.len()];
    for c in 0..cands.len() as u32 {
        if bad[c as usize] {
            let r = find_root(&mut parent, c);
            root_bad[r as usize] = true;
        }
    }
    let mut retype: Vec<bool> = vec![false; n_ids];
    let mut any = false;
    for (c, &(id, blk_id)) in cands.iter().enumerate() {
        let r = find_root(&mut parent, c as u32);
        if !root_bad[r as usize] {
            retype[id as usize] = true;
            t.val_ty[id as usize] = f32_ty;
            b.set_def(id, blk_id, f32_ty);
            any = true;
        }
    }
    if !any {
        return false;
    }
    let mut drop_bc: Vec<bool> = vec![false; n_ids];
    for &(bc, c) in &out_bitcasts {
        if retype[c as usize] {
            t.alias[bc as usize] = c;
            t.removed[bc as usize] = true;
            drop_bc[bc as usize] = true;
        }
    }
    let mut f32_consts: HashMap<u32, SpvId> = HashMap::new();
    let mut f32_undef: Option<SpvId> = None;
    let mut retype_input = |b: &mut SpvBuilder, x: SpvId| -> SpvId {
        let xi = x as usize;
        if retype[xi] {
            x
        } else if f32_src[xi] != 0 {
            f32_src[xi]
        } else if let Some(bits) = t.const_u32[xi] {
            *f32_consts.entry(bits).or_insert_with(|| b.const_f32(bits))
        } else {
            *f32_undef.get_or_insert_with(|| b.undef(f32_ty))
        }
    };
    let mut rewritten = Vec::with_capacity(active_blocks.len());
    for &blk_id in active_blocks {
        let Some(mut blk) = b.blocks.remove(&blk_id) else {
            continue;
        };
        for phi in &mut blk.phis {
            if retype[phi.id as usize] {
                phi.res_ty = f32_ty;
                for (val, _) in &mut phi.incoming {
                    *val = retype_input(b, *val);
                }
            }
        }
        let mut kept: Vec<u32> = Vec::with_capacity(blk.insts.len());
        let mut p = 0usize;
        while p < blk.insts.len() {
            let len = (blk.insts[p] >> 16) as usize;
            let opc = (blk.insts[p] & 0xFFFF) as u16;
            if len == 0 || p + len > blk.insts.len() {
                break;
            }
            let mut inst = blk.insts[p..p + len].to_vec();
            p += len;
            if !is_void_op(opc) && len >= 3 && drop_bc[inst[2] as usize] {
                continue;
            }
            if opc == op::SELECT && len == 6 && retype[inst[2] as usize] {
                inst[1] = f32_ty;
                inst[4] = retype_input(b, inst[4]);
                inst[5] = retype_input(b, inst[5]);
            }
            kept.extend_from_slice(&inst);
        }
        blk.insts = kept;
        rewritten.push((blk_id, blk));
    }
    for (blk_id, blk) in rewritten {
        b.blocks.insert(blk_id, blk);
    }
    t.ensure_len(b.next_id as usize);
    for id in f32_consts.into_values().chain(f32_undef) {
        t.val_ty[id as usize] = f32_ty;
    }
    resolve_all_uses(b, active_blocks, t);
    true
}

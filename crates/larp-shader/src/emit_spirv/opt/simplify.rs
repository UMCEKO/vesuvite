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

use super::*;

pub(super) fn promote_scalar_locals_ssa(
    b: &mut SpvBuilder,
    entry: BlockId,
    active_blocks: &[BlockId],
    t: &mut OptTables,
) -> bool {
    if b.local_vars.is_empty() {
        return false;
    }
    let dom = DomTree::build(b, entry);
    let m = dom.rpo.len();
    if m == 0 {
        return false;
    }

    let n_ids = t.val_ty.len();
    let mut is_scalar_ty = vec![false; n_ids];
    let mut fn_ptr_pointee = vec![0u32; n_ids];
    let mut g = 0usize;
    while g < b.globals.len() {
        let len = (b.globals[g] >> 16) as usize;
        let opc = (b.globals[g] & 0xFFFF) as u16;
        if len == 0 || g + len > b.globals.len() {
            break;
        }
        match opc {
            op::TYPE_BOOL if len >= 2 => {
                let id = b.globals[g + 1] as usize;
                if id < n_ids {
                    is_scalar_ty[id] = true;
                }
            }
            op::TYPE_INT if len >= 4 => {
                let id = b.globals[g + 1] as usize;
                let width = b.globals[g + 2];
                let signed = b.globals[g + 3];
                if id < n_ids && ((width == 32 && signed <= 1) || (width == 64 && signed == 0)) {
                    is_scalar_ty[id] = true;
                }
            }
            op::TYPE_FLOAT if len >= 3 => {
                let id = b.globals[g + 1] as usize;
                let width = b.globals[g + 2];
                if id < n_ids && width == 32 {
                    is_scalar_ty[id] = true;
                }
            }
            op::TYPE_POINTER if len >= 4 => {
                let id = b.globals[g + 1] as usize;
                let sc = b.globals[g + 2];
                let pointee = b.globals[g + 3];
                if sc == storage::FUNCTION && id < n_ids {
                    fn_ptr_pointee[id] = pointee;
                }
            }
            _ => {}
        }
        g += len;
    }

    let mut var_scalar_ty = vec![0u32; n_ids];
    let mut var_cands: Vec<SpvId> = Vec::new();
    let mut lv = 0usize;
    while lv < b.local_vars.len() {
        let len = (b.local_vars[lv] >> 16) as usize;
        let opc = (b.local_vars[lv] & 0xFFFF) as u16;
        if len == 0 || lv + len > b.local_vars.len() {
            break;
        }
        if opc == op::VARIABLE && len == 4 && b.local_vars[lv + 3] == storage::FUNCTION {
            let ptr_ty = b.local_vars[lv + 1] as usize;
            let var_id = b.local_vars[lv + 2];
            if (var_id as usize) < n_ids
                && !t.is_decorated[var_id as usize]
                && ptr_ty < n_ids
            {
                let pointee = fn_ptr_pointee[ptr_ty];
                if (pointee as usize) < n_ids && is_scalar_ty[pointee as usize] {
                    var_scalar_ty[var_id as usize] = pointee;
                    var_cands.push(var_id);
                }
            }
        }
        lv += len;
    }
    if var_cands.is_empty() {
        return false;
    }

    let nc = var_cands.len();
    let mut cand_idx = vec![u32::MAX; n_ids];
    for (ci, &vid) in var_cands.iter().enumerate() {
        cand_idx[vid as usize] = ci as u32;
    }
    let mut escaped = vec![false; nc];
    let mut loads = vec![0u32; nc];
    let mut stores = vec![0u32; nc];
    let mut def_blks: Vec<Vec<usize>> = vec![Vec::new(); nc];
    let mut use_before_def: Vec<Vec<usize>> = vec![Vec::new(); nc];
    let mut killed: Vec<HashSet<usize>> = vec![HashSet::new(); nc];

    for &blk_id in active_blocks {
        let rpo_opt = dom.pos.get(&blk_id).copied();
        let Some(blk) = b.blocks.get(&blk_id) else {
            continue;
        };
        for phi in &blk.phis {
            for &(val, _) in &phi.incoming {
                let rv = resolve(&mut t.alias, val) as usize;
                if rv < n_ids && cand_idx[rv] != u32::MAX {
                    escaped[cand_idx[rv] as usize] = true;
                }
            }
        }
        if let Some(ref term) = blk.term
            && term.len() > 1
        {
            let opc = (term[0] & 0xFFFF) as u16;
            if matches!(opc, op::BRANCH_CONDITIONAL | op::SWITCH | op::RETURN_VALUE) {
                let rv = resolve(&mut t.alias, term[1]) as usize;
                if rv < n_ids && cand_idx[rv] != u32::MAX {
                    escaped[cand_idx[rv] as usize] = true;
                }
            }
        }
        let mut seen_def: HashSet<usize> = HashSet::new();
        let mut seen_ubd: HashSet<usize> = HashSet::new();
        let mut p = 0usize;
        while p < blk.insts.len() {
            let len = (blk.insts[p] >> 16) as usize;
            let opc = (blk.insts[p] & 0xFFFF) as u16;
            if len == 0 || p + len > blk.insts.len() {
                break;
            }
            if opc == op::STORE && len == 3 {
                let ptr = resolve(&mut t.alias, blk.insts[p + 1]) as usize;
                let val = resolve(&mut t.alias, blk.insts[p + 2]) as usize;
                if val < n_ids && cand_idx[val] != u32::MAX {
                    escaped[cand_idx[val] as usize] = true;
                }
                if ptr < n_ids && cand_idx[ptr] != u32::MAX {
                    let ci = cand_idx[ptr] as usize;
                    let expected_ty = var_scalar_ty[ptr];
                    if let Some(ri) = rpo_opt
                        && val < t.val_ty.len()
                        && t.val_ty[val] == expected_ty
                    {
                        stores[ci] = stores[ci].saturating_add(1);
                        if seen_def.insert(ci) {
                            def_blks[ci].push(ri);
                            killed[ci].insert(ri);
                        }
                    } else {
                        escaped[ci] = true;
                    }
                }
            } else if opc == op::LOAD && len == 4 {
                let ty = blk.insts[p + 1];
                let id = blk.insts[p + 2] as usize;
                let ptr = resolve(&mut t.alias, blk.insts[p + 3]) as usize;
                if ptr < n_ids && cand_idx[ptr] != u32::MAX {
                    let ci = cand_idx[ptr] as usize;
                    let expected_ty = var_scalar_ty[ptr];
                    if let Some(ri) = rpo_opt
                        && ty == expected_ty
                        && id < t.is_decorated.len()
                        && !t.is_decorated[id]
                    {
                        loads[ci] = loads[ci].saturating_add(1);
                        if !seen_def.contains(&ci) && seen_ubd.insert(ci) {
                            use_before_def[ci].push(ri);
                        }
                    } else {
                        escaped[ci] = true;
                    }
                }
            } else {
                for_each_id_operand(opc, len, |k| {
                    let op_id = resolve(&mut t.alias, blk.insts[p + k]) as usize;
                    if op_id < n_ids && cand_idx[op_id] != u32::MAX {
                        escaped[cand_idx[op_id] as usize] = true;
                    }
                });
            }
            p += len;
        }
    }

    let mut df: Vec<Vec<usize>> = vec![Vec::new(); m];
    for b_idx in 1..m {
        if dom.preds[b_idx].len() < 2 {
            continue;
        }
        let Some(idom_b) = dom.idom[b_idx] else {
            continue;
        };
        for &p_idx in &dom.preds[b_idx] {
            let mut runner = p_idx;
            while runner != idom_b {
                if !df[runner].contains(&b_idx) {
                    df[runner].push(b_idx);
                }
                let Some(next) = dom.idom[runner] else {
                    break;
                };
                if next == runner {
                    break;
                }
                runner = next;
            }
        }
    }

    let mut eligible: Vec<(usize, Vec<usize>, u32)> = Vec::new();
    for ci in 0..nc {
        if escaped[ci] || loads[ci] == 0 || stores[ci] == 0 {
            continue;
        }
        let mut live_in = vec![false; m];
        let mut q: VecDeque<usize> = VecDeque::new();
        for &u in &use_before_def[ci] {
            if !live_in[u] {
                live_in[u] = true;
                q.push_back(u);
            }
        }
        while let Some(u) = q.pop_front() {
            for &p_idx in &dom.preds[u] {
                if !killed[ci].contains(&p_idx) && !live_in[p_idx] {
                    live_in[p_idx] = true;
                    q.push_back(p_idx);
                }
            }
        }
        let mut in_idf = vec![false; m];
        let mut in_work = vec![false; m];
        let mut work: VecDeque<usize> = VecDeque::new();
        for &d in &def_blks[ci] {
            if !in_work[d] {
                in_work[d] = true;
                work.push_back(d);
            }
        }
        let mut idf_blocks: Vec<usize> = Vec::new();
        let mut over_budget = false;
        while let Some(x) = work.pop_front() {
            for &y in &df[x] {
                if live_in[y] && !in_idf[y] {
                    in_idf[y] = true;
                    idf_blocks.push(y);
                    if idf_blocks.len() > SSA_MAX_PHIS_PER_VAR {
                        over_budget = true;
                        break;
                    }
                    if !in_work[y] {
                        in_work[y] = true;
                        work.push_back(y);
                    }
                }
            }
            if over_budget {
                break;
            }
        }
        if over_budget {
            continue;
        }
        idf_blocks.sort_unstable();
        eligible.push((ci, idf_blocks, loads[ci].saturating_add(stores[ci])));
    }
    if eligible.is_empty() {
        return false;
    }

    eligible.sort_by(|a, b| {
        let lhs = u64::from(a.2) * (b.1.len().max(1) as u64);
        let rhs = u64::from(b.2) * (a.1.len().max(1) as u64);
        rhs.cmp(&lhs).then_with(|| b.2.cmp(&a.2)).then_with(|| a.0.cmp(&b.0))
    });

    let mut total_phis = 0usize;
    let mut prom_idx = vec![u32::MAX; n_ids];
    let mut prom_ty: Vec<SpvId> = Vec::new();
    let mut inserted_phis: Vec<Vec<(usize, SpvId)>> = vec![Vec::new(); m];
    for (ci, idf_blocks, _) in eligible {
        if total_phis + idf_blocks.len() > SSA_MAX_TOTAL_PHIS {
            continue;
        }
        let vid = var_cands[ci];
        let scalar_ty = var_scalar_ty[vid as usize];
        let p_idx = prom_ty.len();
        prom_idx[vid as usize] = p_idx as u32;
        prom_ty.push(scalar_ty);
        total_phis += idf_blocks.len();
        for b_rpo in idf_blocks {
            let phi_id = b.emit_phi(dom.rpo[b_rpo], scalar_ty);
            t.ensure_len(b.next_id as usize);
            t.val_ty[phi_id as usize] = scalar_ty;
            inserted_phis[b_rpo].push((p_idx, phi_id));
        }
    }
    let num_promoted = prom_ty.len();
    if num_promoted == 0 {
        return false;
    }

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); m];
    for (i, &blk_id) in dom.rpo.iter().enumerate() {
        if let Some(term) = b.blocks.get(&blk_id).and_then(|bd| bd.term.as_deref()) {
            for s in term_succs(term) {
                if let Some(&si) = dom.pos.get(&s)
                    && !succs[i].contains(&si)
                {
                    succs[i].push(si);
                }
            }
        }
    }

    let mut stacks: Vec<Vec<SpvId>> = vec![Vec::new(); num_promoted];
    let mut phi_incoming: HashMap<SpvId, Vec<(SpvId, BlockId)>> = HashMap::new();
    let mut dfs: Vec<(usize, usize, Vec<usize>)> = Vec::new();

    let enter_block = |u: usize,
                       b: &mut SpvBuilder,
                       t: &mut OptTables,
                       stacks: &mut [Vec<SpvId>],
                       phi_incoming: &mut HashMap<SpvId, Vec<(SpvId, BlockId)>>|
     -> Vec<usize> {
        let blk_id = dom.rpo[u];
        let mut pushed: Vec<usize> = Vec::new();
        for &(p_idx, phi_id) in &inserted_phis[u] {
            stacks[p_idx].push(phi_id);
            pushed.push(p_idx);
        }
        let raw = b
            .blocks
            .get_mut(&blk_id)
            .map(|blk| std::mem::take(&mut blk.insts))
            .unwrap_or_default();
        let mut kept = Vec::with_capacity(raw.len());
        let mut p = 0usize;
        while p < raw.len() {
            let len = (raw[p] >> 16) as usize;
            let opc = (raw[p] & 0xFFFF) as u16;
            if len == 0 || p + len > raw.len() {
                break;
            }
            if opc == op::STORE && len == 3 {
                let ptr = resolve(&mut t.alias, raw[p + 1]) as usize;
                if ptr < prom_idx.len() && prom_idx[ptr] != u32::MAX {
                    let p_idx = prom_idx[ptr] as usize;
                    let val = resolve(&mut t.alias, raw[p + 2]);
                    stacks[p_idx].push(val);
                    pushed.push(p_idx);
                    p += len;
                    continue;
                }
            } else if opc == op::LOAD && len == 4 {
                let ptr = resolve(&mut t.alias, raw[p + 3]) as usize;
                if ptr < prom_idx.len() && prom_idx[ptr] != u32::MAX {
                    let p_idx = prom_idx[ptr] as usize;
                    let id = raw[p + 2] as usize;
                    let val = if let Some(&v) = stacks[p_idx].last() {
                        resolve(&mut t.alias, v)
                    } else {
                        let u_id = b.undef(prom_ty[p_idx]);
                        t.ensure_len(b.next_id as usize);
                        t.val_ty[u_id as usize] = prom_ty[p_idx];
                        u_id
                    };
                    t.alias[id] = val;
                    t.removed[id] = true;
                    p += len;
                    continue;
                }
            }
            kept.extend_from_slice(&raw[p..p + len]);
            p += len;
        }
        if let Some(blk) = b.blocks.get_mut(&blk_id) {
            blk.insts = kept;
        }
        for &s_rpo in &succs[u] {
            for &(p_idx, phi_id) in &inserted_phis[s_rpo] {
                let val = if let Some(&v) = stacks[p_idx].last() {
                    resolve(&mut t.alias, v)
                } else {
                    let u_id = b.undef(prom_ty[p_idx]);
                    t.ensure_len(b.next_id as usize);
                    t.val_ty[u_id as usize] = prom_ty[p_idx];
                    u_id
                };
                phi_incoming.entry(phi_id).or_default().push((val, blk_id));
            }
        }
        pushed
    };

    let root_pushed = enter_block(0, b, t, &mut stacks, &mut phi_incoming);
    dfs.push((0, 0, root_pushed));
    while !dfs.is_empty() {
        let next_child = {
            let (u, child_idx, _) = dfs.last_mut().unwrap();
            let u_val = *u;
            if *child_idx < dom.children[u_val].len() {
                let c = dom.children[u_val][*child_idx];
                *child_idx += 1;
                Some(c)
            } else {
                None
            }
        };
        if let Some(c) = next_child {
            let c_pushed = enter_block(c, b, t, &mut stacks, &mut phi_incoming);
            dfs.push((c, 0, c_pushed));
        } else {
            let (_, _, pushed) = dfs.pop().unwrap();
            for p_idx in pushed.into_iter().rev() {
                stacks[p_idx].pop();
            }
        }
    }

    for (b_rpo, phis) in inserted_phis.iter().enumerate() {
        if phis.is_empty() {
            continue;
        }
        let blk_id = dom.rpo[b_rpo];
        for &(_, phi_id) in phis {
            if let Some(incoming) = phi_incoming.remove(&phi_id) {
                b.set_phi_operands(blk_id, phi_id, &incoming);
            }
        }
    }
    resolve_all_uses(b, active_blocks, t);
    true
}

pub(super) fn forward_single_store_vars(
    b: &mut SpvBuilder,
    dom: &DomTree,
    active_blocks: &[BlockId],
    t: &mut OptTables,
) -> bool {
    let n_ids = t.is_local_var.len();
    let mut store_count: Vec<u32> = vec![0; n_ids];
    let mut store_site: Vec<(usize, usize, SpvId)> = vec![(usize::MAX, 0, 0); n_ids];
    let mut escaped: Vec<bool> = vec![false; n_ids];

    for &blk_id in active_blocks {
        let Some(blk) = b.blocks.get(&blk_id) else {
            continue;
        };
        let blk_rpo = dom.pos.get(&blk_id).copied();
        let mut p = 0usize;
        while p < blk.insts.len() {
            let len = (blk.insts[p] >> 16) as usize;
            let opc = (blk.insts[p] & 0xFFFF) as u16;
            if len == 0 || p + len > blk.insts.len() {
                break;
            }
            if opc == op::STORE && len == 3 {
                let ptr = blk.insts[p + 1] as usize;
                let val = resolve(&mut t.alias, blk.insts[p + 2]);
                if ptr < n_ids && t.is_local_var[ptr] {
                    store_count[ptr] = store_count[ptr].saturating_add(1);
                    if let Some(ri) = blk_rpo {
                        store_site[ptr] = (ri, p, val);
                    } else {
                        escaped[ptr] = true;
                    }
                }
            } else if opc == op::LOAD && len == 4 {
                // Direct load of a local var does not escape it.
            } else {
                for_each_id_operand(opc, len, |k| {
                    let op_id = blk.insts[p + k] as usize;
                    if op_id < n_ids && t.is_local_var[op_id] {
                        escaped[op_id] = true;
                    }
                });
            }
            p += len;
        }
    }

    let mut changed = false;
    for (rpo_idx, &blk_id) in dom.rpo.iter().enumerate() {
        let Some(blk) = b.blocks.get_mut(&blk_id) else {
            continue;
        };
        let mut kept = Vec::with_capacity(blk.insts.len());
        let mut p = 0usize;
        let mut blk_changed = false;
        while p < blk.insts.len() {
            let len = (blk.insts[p] >> 16) as usize;
            let opc = (blk.insts[p] & 0xFFFF) as u16;
            if len == 0 || p + len > blk.insts.len() {
                break;
            }
            if opc == op::LOAD && len == 4 {
                let ty = blk.insts[p + 1];
                let id = blk.insts[p + 2];
                let ptr = blk.insts[p + 3] as usize;
                if ptr < n_ids
                    && t.is_local_var[ptr]
                    && store_count[ptr] == 1
                    && !escaped[ptr]
                {
                    let (s_blk, s_pos, s_val) = store_site[ptr];
                    let s_val = resolve(&mut t.alias, s_val);
                    let dominated = (s_blk != rpo_idx && dom.dominates(s_blk, rpo_idx))
                        || (s_blk == rpo_idx && p > s_pos);
                    if dominated
                        && (s_val as usize) < t.val_ty.len()
                        && t.val_ty[s_val as usize] == ty
                    {
                        t.alias[id as usize] = s_val;
                        t.removed[id as usize] = true;
                        blk_changed = true;
                        changed = true;
                        p += len;
                        continue;
                    }
                }
            }
            kept.extend_from_slice(&blk.insts[p..p + len]);
            p += len;
        }
        if blk_changed {
            blk.insts = kept;
        }
    }
    changed
}

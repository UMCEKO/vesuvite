use super::*;

struct LocalScan {
    var_cands: Vec<SpvId>,
    cand_idx: Vec<u32>,
    var_scalar_ty: Vec<SpvId>,
    escaped: Vec<bool>,
    loads: Vec<u32>,
    stores: Vec<u32>,
    def_blks: Vec<Vec<usize>>,
    use_before_def: Vec<Vec<usize>>,
}

impl LocalScan {
    fn cand_of(&self, ptr: SpvId) -> Option<usize> {
        let ci = *self.cand_idx.get(ptr as usize)?;
        (ci != u32::MAX && !self.escaped[ci as usize]).then_some(ci as usize)
    }
}

fn scan_scalar_locals(
    b: &SpvBuilder,
    dom: &DomTree,
    active_blocks: &[BlockId],
    t: &mut OptTables,
) -> Option<LocalScan> {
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
            if (var_id as usize) < n_ids && !t.is_decorated[var_id as usize] && ptr_ty < n_ids {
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
        return None;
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
    let mut def_seen = vec![usize::MAX; nc];
    let mut ubd_seen = vec![usize::MAX; nc];

    for (seq, &blk_id) in active_blocks.iter().enumerate() {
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
                    if let Some(ri) = rpo_opt
                        && val < t.val_ty.len()
                        && t.val_ty[val] == var_scalar_ty[ptr]
                    {
                        stores[ci] = stores[ci].saturating_add(1);
                        if def_seen[ci] != seq {
                            def_seen[ci] = seq;
                            def_blks[ci].push(ri);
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
                    if let Some(ri) = rpo_opt
                        && ty == var_scalar_ty[ptr]
                        && id < t.is_decorated.len()
                        && !t.is_decorated[id]
                    {
                        loads[ci] = loads[ci].saturating_add(1);
                        if def_seen[ci] != seq && ubd_seen[ci] != seq {
                            ubd_seen[ci] = seq;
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

    Some(LocalScan {
        var_cands,
        cand_idx,
        var_scalar_ty,
        escaped,
        loads,
        stores,
        def_blks,
        use_before_def,
    })
}

struct LiveIn {
    live: Vec<u32>,
    kill: Vec<u32>,
    stamp: u32,
    stack: Vec<usize>,
}

impl LiveIn {
    fn new(m: usize) -> Self {
        Self {
            live: vec![0; m],
            kill: vec![0; m],
            stamp: 0,
            stack: Vec::new(),
        }
    }

    fn compute(&mut self, dom: &DomTree, defs: &[usize], ubd: &[usize]) {
        self.stamp += 1;
        let s = self.stamp;
        for &d in defs {
            self.kill[d] = s;
        }
        self.stack.clear();
        for &u in ubd {
            if self.live[u] != s {
                self.live[u] = s;
                self.stack.push(u);
            }
        }
        while let Some(u) = self.stack.pop() {
            for &p in &dom.preds[u] {
                if self.kill[p] != s && self.live[p] != s {
                    self.live[p] = s;
                    self.stack.push(p);
                }
            }
        }
    }

    fn is_live(&self, blk: usize) -> bool {
        self.live[blk] == self.stamp
    }
}

fn dominance_frontiers(dom: &DomTree) -> Vec<Vec<usize>> {
    let m = dom.rpo.len();
    let mut df: Vec<Vec<usize>> = vec![Vec::new(); m];
    let mut last_df_mark = vec![u32::MAX; m];
    for b_idx in 1..m {
        if dom.preds[b_idx].len() < 2 {
            continue;
        }
        let Some(idom_b) = dom.idom[b_idx] else {
            continue;
        };
        for &p_idx in &dom.preds[b_idx] {
            let mut runner = p_idx;
            while runner != idom_b && last_df_mark[runner] != b_idx as u32 {
                last_df_mark[runner] = b_idx as u32;
                df[runner].push(b_idx);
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
    df
}

fn rpo_succs(b: &SpvBuilder, dom: &DomTree) -> Vec<Vec<usize>> {
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); dom.rpo.len()];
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
    succs
}

fn all_preds_by_rpo(b: &SpvBuilder, dom: &DomTree, active_blocks: &[BlockId]) -> Vec<Vec<BlockId>> {
    let mut all: Vec<Vec<BlockId>> = vec![Vec::new(); dom.rpo.len()];
    for &blk_id in active_blocks {
        let Some(term) = b.blocks.get(&blk_id).and_then(|bd| bd.term.as_deref()) else {
            continue;
        };
        for s in term_succs(term) {
            if let Some(&si) = dom.pos.get(&s)
                && all[si].last() != Some(&blk_id)
            {
                all[si].push(blk_id);
            }
        }
    }
    all
}

fn typed_undef(b: &mut SpvBuilder, t: &mut OptTables, ty: SpvId) -> SpvId {
    let id = b.undef(ty);
    t.ensure_len(b.next_id as usize);
    t.val_ty[id as usize] = ty;
    id
}

pub(super) fn promote_scalar_locals_ssa(
    b: &mut SpvBuilder,
    dom: &DomTree,
    active_blocks: &[BlockId],
    t: &mut OptTables,
) -> bool {
    let m = dom.rpo.len();
    if m == 0 || b.local_vars.is_empty() {
        return false;
    }
    let Some(scan) = scan_scalar_locals(b, dom, active_blocks, t) else {
        return false;
    };
    let df = dominance_frontiers(dom);
    let all_preds = all_preds_by_rpo(b, dom, active_blocks);

    let mut live = LiveIn::new(m);
    let mut idf_mark = vec![0u32; m];
    let mut work_mark = vec![0u32; m];
    let mut work: Vec<usize> = Vec::new();
    let mut eligible: Vec<(i64, usize, Vec<usize>, usize)> = Vec::new();
    for ci in 0..scan.var_cands.len() {
        if scan.escaped[ci] || scan.loads[ci] == 0 || scan.stores[ci] == 0 {
            continue;
        }
        live.compute(dom, &scan.def_blks[ci], &scan.use_before_def[ci]);
        let s = live.stamp;
        work.clear();
        for &d in &scan.def_blks[ci] {
            if work_mark[d] != s {
                work_mark[d] = s;
                work.push(d);
            }
        }
        let mut idf_blocks: Vec<usize> = Vec::new();
        let mut incoming = 0usize;
        while let Some(x) = work.pop() {
            for &y in &df[x] {
                if live.is_live(y) && idf_mark[y] != s {
                    idf_mark[y] = s;
                    idf_blocks.push(y);
                    incoming += all_preds[y].len();
                    if work_mark[y] != s {
                        work_mark[y] = s;
                        work.push(y);
                    }
                }
            }
        }
        let mem_words = 4 + 4 * u64::from(scan.loads[ci]) + 3 * u64::from(scan.stores[ci]);
        let phi_words = 3 * idf_blocks.len() as u64 + 2 * incoming as u64;
        if phi_words > SSA_PHI_WORD_RATIO as u64 * mem_words {
            continue;
        }
        idf_blocks.sort_unstable();
        eligible.push((mem_words as i64 - phi_words as i64, ci, idf_blocks, incoming));
    }
    if eligible.is_empty() {
        return false;
    }
    eligible.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));

    let n_ids = scan.cand_idx.len();
    let mut total_incoming = 0usize;
    let mut prom_idx = vec![u32::MAX; n_ids];
    let mut prom_ty: Vec<SpvId> = Vec::new();
    let mut inserted_phis: Vec<Vec<(usize, SpvId)>> = vec![Vec::new(); m];
    for (_, ci, idf_blocks, incoming) in eligible {
        if total_incoming + incoming > SSA_MAX_TOTAL_INCOMING {
            continue;
        }
        total_incoming += incoming;
        let vid = scan.var_cands[ci];
        let scalar_ty = scan.var_scalar_ty[vid as usize];
        let p_idx = prom_ty.len();
        prom_idx[vid as usize] = p_idx as u32;
        prom_ty.push(scalar_ty);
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

    let succs = rpo_succs(b, dom);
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
                    let val = match stacks[p_idx].last() {
                        Some(&v) => resolve(&mut t.alias, v),
                        None => typed_undef(b, t, prom_ty[p_idx]),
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
                let val = match stacks[p_idx].last() {
                    Some(&v) => resolve(&mut t.alias, v),
                    None => typed_undef(b, t, prom_ty[p_idx]),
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
        let blk_id = dom.rpo[b_rpo];
        for &(p_idx, phi_id) in phis {
            let mut incoming = phi_incoming.remove(&phi_id).unwrap_or_default();
            // Structurally kept blocks outside the RPO still branch here, so spirv-val needs their edges.
            for &pred in &all_preds[b_rpo] {
                if !dom.pos.contains_key(&pred) {
                    incoming.push((typed_undef(b, t, prom_ty[p_idx]), pred));
                }
            }
            b.set_phi_operands(blk_id, phi_id, &incoming);
        }
    }
    resolve_all_uses(b, active_blocks, t);
    true
}

pub(super) fn eliminate_dead_local_stores(
    b: &mut SpvBuilder,
    dom: &DomTree,
    active_blocks: &[BlockId],
    t: &mut OptTables,
) -> bool {
    let m = dom.rpo.len();
    if m == 0 || b.local_vars.is_empty() {
        return false;
    }
    let Some(scan) = scan_scalar_locals(b, dom, active_blocks, t) else {
        return false;
    };
    let nc = scan.var_cands.len();
    if !(0..nc).any(|ci| !scan.escaped[ci] && scan.stores[ci] > 0) {
        return false;
    }

    let mut pending: Vec<Option<usize>> = vec![None; nc];
    let mut touched: Vec<usize> = Vec::new();
    let mut tail_stores: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nc];
    let mut dead: Vec<Vec<usize>> = vec![Vec::new(); m];
    for &blk_id in active_blocks {
        let Some(&ri) = dom.pos.get(&blk_id) else {
            continue;
        };
        let Some(blk) = b.blocks.get(&blk_id) else {
            continue;
        };
        let mut p = 0usize;
        while p < blk.insts.len() {
            let len = (blk.insts[p] >> 16) as usize;
            let opc = (blk.insts[p] & 0xFFFF) as u16;
            if len == 0 || p + len > blk.insts.len() {
                break;
            }
            if opc == op::STORE && len == 3 {
                if let Some(ci) = scan.cand_of(resolve(&mut t.alias, blk.insts[p + 1])) {
                    match pending[ci].replace(p) {
                        Some(prev) => dead[ri].push(prev),
                        None => touched.push(ci),
                    }
                }
            } else if opc == op::LOAD
                && len == 4
                && let Some(ci) = scan.cand_of(resolve(&mut t.alias, blk.insts[p + 3]))
            {
                pending[ci] = None;
            }
            p += len;
        }
        for ci in touched.drain(..) {
            if let Some(off) = pending[ci].take() {
                tail_stores[ci].push((ri, off));
            }
        }
    }

    let succs = rpo_succs(b, dom);
    let mut live = LiveIn::new(m);
    for (ci, tails) in tail_stores.iter().enumerate() {
        if tails.is_empty() {
            continue;
        }
        live.compute(dom, &scan.def_blks[ci], &scan.use_before_def[ci]);
        for &(ri, off) in tails {
            if !succs[ri].iter().any(|&s| live.is_live(s)) {
                dead[ri].push(off);
            }
        }
    }

    let mut changed = false;
    for (ri, offs) in dead.iter_mut().enumerate() {
        if offs.is_empty() {
            continue;
        }
        offs.sort_unstable();
        let Some(blk) = b.blocks.get_mut(&dom.rpo[ri]) else {
            continue;
        };
        let mut kept = Vec::with_capacity(blk.insts.len());
        let mut k = 0usize;
        let mut p = 0usize;
        while p < blk.insts.len() {
            let len = (blk.insts[p] >> 16) as usize;
            if len == 0 || p + len > blk.insts.len() {
                kept.extend_from_slice(&blk.insts[p..]);
                break;
            }
            if k < offs.len() && offs[k] == p {
                k += 1;
            } else {
                kept.extend_from_slice(&blk.insts[p..p + len]);
            }
            p += len;
        }
        blk.insts = kept;
        changed = true;
    }
    changed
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

use super::*;

/// Euler-tour entry/exit stamps of the dominator tree rooted at block 0; unreached blocks keep `tin == u32::MAX`.
pub(super) fn euler_dom(idom: &[Option<usize>]) -> (Vec<u32>, Vec<u32>) {
    let m = idom.len();
    let mut tin = vec![u32::MAX; m];
    let mut tout = vec![0u32; m];
    if m == 0 {
        return (tin, tout);
    }
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); m];
    for (b, p) in idom.iter().enumerate().skip(1) {
        if let &Some(p) = p
            && p != b
        {
            children[p].push(b);
        }
    }
    let mut timer = 0u32;
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    tin[0] = timer;
    timer += 1;
    while let Some(&mut (u, ref mut next)) = stack.last_mut() {
        if let Some(&c) = children[u].get(*next) {
            *next += 1;
            tin[c] = timer;
            timer += 1;
            stack.push((c, 0));
        } else {
            tout[u] = timer;
            timer += 1;
            stack.pop();
        }
    }
    (tin, tout)
}

impl SpvBuilder {
    pub fn demote_non_dominated_ssa(&mut self, block_order: &[BlockId]) {
        let m = block_order.len();
        if m == 0 {
            return;
        }
        let mut pos: HashMap<BlockId, usize> = HashMap::with_capacity(m);
        for (i, &blk) in block_order.iter().enumerate() {
            pos.insert(blk, i);
        }
        let mut preds = vec![Vec::new(); m];
        for (i, &blk) in block_order.iter().enumerate() {
            if let Some(b) = self.blocks.get(&blk) {
                for &s in &b.succs {
                    if let Some(&si) = pos.get(&s) {
                        preds[si].push(i);
                    }
                }
            }
        }
        let mut idom = vec![None; m];
        idom[0] = Some(0);
        let mut changed = true;
        while changed {
            changed = false;
            for u in 1..m {
                let mut new_idom = None;
                for &p in &preds[u] {
                    if idom[p].is_none() {
                        continue;
                    }
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(mut cur) => {
                            let mut a = p;
                            while a != cur {
                                while a > cur {
                                    a = idom[a].expect("idom");
                                }
                                while cur > a {
                                    cur = idom[cur].expect("idom");
                                }
                            }
                            a
                        }
                    });
                }
                if new_idom.is_some() && idom[u] != new_idom {
                    idom[u] = new_idom;
                    changed = true;
                }
            }
        }
        let (tin, tout) = euler_dom(&idom);
        let dom = |a: usize, b: usize| -> bool {
            a == b
                || (tin[a] != u32::MAX && tin[b] != u32::MAX && tin[a] <= tin[b] && tout[b] <= tout[a])
        };

        let mut need_spill: Vec<(SpvId, SpvId)> = Vec::new();
        let mut spill_seen: HashMap<SpvId, bool> = HashMap::new();
        let mut has_dead_def_use = false;
        let mut check_use = |op_id: SpvId, use_idx: usize| {
            if let Some(&(def_blk, ty)) = self.defs.get(&op_id) {
                match pos.get(&def_blk) {
                    Some(&def_idx) => {
                        if !dom(def_idx, use_idx) && spill_seen.insert(op_id, true).is_none() {
                            need_spill.push((op_id, ty));
                        }
                    }
                    None => has_dead_def_use = true,
                }
            }
        };

        for (u, &blk) in block_order.iter().enumerate() {
            let Some(b) = self.blocks.get(&blk) else {
                continue;
            };
            for phi in &b.phis {
                for &(val, pred_blk) in &phi.incoming {
                    if let Some(&pi) = pos.get(&pred_blk) {
                        check_use(val, pi);
                    }
                }
            }
            let mut off = 0;
            while off < b.insts.len() {
                let w0 = b.insts[off];
                let len = (w0 >> 16) as usize;
                let opc = (w0 & 0xFFFF) as u16;
                if len == 0 || off + len > b.insts.len() {
                    break;
                }
                for_each_id_operand(opc, len, |k| check_use(b.insts[off + k], u));
                off += len;
            }
            if let Some(term) = &b.term
                && !term.is_empty()
            {
                let opc = (term[0] & 0xFFFF) as u16;
                if matches!(opc, op::BRANCH_CONDITIONAL | op::SWITCH | op::RETURN_VALUE)
                    && term.len() > 1
                {
                    check_use(term[1], u);
                }
            }
        }

        if need_spill.is_empty() && !has_dead_def_use {
            return;
        }

        let mut var_for: HashMap<SpvId, (SpvId, SpvId)> = HashMap::with_capacity(need_spill.len());
        for (val, ty) in need_spill {
            let ptr_ty = self.ty_ptr(storage::FUNCTION, ty);
            let var = self.add_local_var(ptr_ty);
            var_for.insert(val, (var, ty));
        }

        let mut dead_undefs: HashMap<SpvId, SpvId> = HashMap::new();
        let mut get_undef = |this: &mut Self, ty: SpvId| -> SpvId {
            *dead_undefs.entry(ty).or_insert_with(|| this.undef(ty))
        };

        for &blk in block_order {
            let Some(b) = self.blocks.get_mut(&blk) else {
                continue;
            };
            let mut phi_stores = Vec::new();
            for phi in &b.phis {
                if let Some(&(var, _)) = var_for.get(&phi.id) {
                    push_inst(&mut phi_stores, op::STORE, &[var, phi.id]);
                }
            }
            let mut new_insts = Vec::with_capacity(phi_stores.len() + b.insts.len());
            new_insts.extend_from_slice(&phi_stores);
            let mut off = 0;
            while off < b.insts.len() {
                let w0 = b.insts[off];
                let len = (w0 >> 16) as usize;
                let opc = (w0 & 0xFFFF) as u16;
                if len == 0 || off + len > b.insts.len() {
                    break;
                }
                new_insts.extend_from_slice(&b.insts[off..off + len]);
                if !is_void_op(opc) && len >= 3 {
                    let res_id = b.insts[off + 2];
                    if let Some(&(var, _)) = var_for.get(&res_id)
                        && self.defs.get(&res_id).is_some_and(|&(db, _)| db == blk)
                    {
                        push_inst(&mut new_insts, op::STORE, &[var, res_id]);
                    }
                }
                off += len;
            }
            b.insts = new_insts;
        }

        let mut pred_end_loads: HashMap<BlockId, Vec<u32>> = HashMap::new();
        for (u, &blk) in block_order.iter().enumerate() {
            let mut loaded: HashMap<SpvId, SpvId> = HashMap::new();
            let mut loads: Vec<u32> = Vec::new();

            let mut insts = std::mem::take(&mut self.blocks.get_mut(&blk).expect("blk").insts);
            let mut off = 0;
            while off < insts.len() {
                let w0 = insts[off];
                let len = (w0 >> 16) as usize;
                let opc = (w0 & 0xFFFF) as u16;
                if len == 0 || off + len > insts.len() {
                    break;
                }
                for_each_id_operand(opc, len, |k| {
                    let op_id = insts[off + k];
                    if let Some(&(def_blk, ty)) = self.defs.get(&op_id) {
                        match pos.get(&def_blk) {
                            Some(&def_idx) if !dom(def_idx, u) => {
                                if let Some(&(var, vty)) = var_for.get(&op_id) {
                                    let lid = *loaded.entry(op_id).or_insert_with(|| {
                                        let id = self.alloc_id();
                                        push_inst(&mut loads, op::LOAD, &[vty, id, var]);
                                        id
                                    });
                                    insts[off + k] = lid;
                                }
                            }
                            None => insts[off + k] = get_undef(self, ty),
                            _ => {}
                        }
                    }
                });
                off += len;
            }

            let mut term = self.blocks.get_mut(&blk).expect("blk").term.take();
            if let Some(ref mut t) = term
                && !t.is_empty()
            {
                let opc = (t[0] & 0xFFFF) as u16;
                if matches!(opc, op::BRANCH_CONDITIONAL | op::SWITCH | op::RETURN_VALUE)
                    && t.len() > 1
                {
                    let op_id = t[1];
                    if let Some(&(def_blk, ty)) = self.defs.get(&op_id) {
                        match pos.get(&def_blk) {
                            Some(&def_idx) if !dom(def_idx, u) => {
                                if let Some(&(var, vty)) = var_for.get(&op_id) {
                                    let lid = *loaded.entry(op_id).or_insert_with(|| {
                                        let id = self.alloc_id();
                                        push_inst(&mut loads, op::LOAD, &[vty, id, var]);
                                        id
                                    });
                                    t[1] = lid;
                                }
                            }
                            None => t[1] = get_undef(self, ty),
                            _ => {}
                        }
                    }
                }
            }

            let mut phis = std::mem::take(&mut self.blocks.get_mut(&blk).expect("blk").phis);
            for phi in &mut phis {
                for (val, pred_blk) in &mut phi.incoming {
                    let Some(&pi) = pos.get(pred_blk) else {
                        continue;
                    };
                    if let Some(&(def_blk, ty)) = self.defs.get(val) {
                        match pos.get(&def_blk) {
                            Some(&def_idx) if !dom(def_idx, pi) => {
                                if let Some(&(var, vty)) = var_for.get(val) {
                                    let lid = self.alloc_id();
                                    push_inst(
                                        pred_end_loads.entry(*pred_blk).or_default(),
                                        op::LOAD,
                                        &[vty, lid, var],
                                    );
                                    *val = lid;
                                }
                            }
                            None => *val = get_undef(self, ty),
                            _ => {}
                        }
                    }
                }
            }

            let b = self.blocks.get_mut(&blk).expect("blk");
            if !loads.is_empty() {
                loads.extend_from_slice(&insts);
                b.insts = loads;
            } else {
                b.insts = insts;
            }
            b.term = term;
            b.phis = phis;
        }

        for (pred_blk, extra) in pred_end_loads {
            if let Some(b) = self.blocks.get_mut(&pred_blk) {
                b.insts.extend_from_slice(&extra);
            }
        }
    }
}

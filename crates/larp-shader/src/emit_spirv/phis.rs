use super::*;

pub(super) fn compute_live_made_phis(ctx: &LowerCtx<'_>) -> HashSet<Value> {
    let mut phi_args: HashMap<Value, &[Value]> = HashMap::new();
    for blk in &ctx.p.blocks {
        for phi in &blk.phis {
            if ctx.split_facts.made_of.makes.contains(&phi.value) {
                phi_args.insert(phi.value, &phi.args);
            }
        }
    }
    let mut live: HashSet<Value> = ctx.made_read_vals.clone();
    let mut work: Vec<Value> = live.iter().copied().collect();
    while let Some(v) = work.pop() {
        if let Some(args) = phi_args.get(&v) {
            for &a in *args {
                if live.insert(a) {
                    work.push(a);
                }
            }
        }
    }
    live
}
pub(super) fn compute_live_phis(ctx: &LowerCtx<'_>) -> HashSet<Value> {
    let mut phi_args: HashMap<Value, &[Value]> = HashMap::new();
    for blk in &ctx.p.blocks {
        for phi in &blk.phis {
            phi_args.insert(phi.value, &phi.args);
        }
    }
    let mut live: HashSet<Value> = ctx.read_vals.clone();
    let mut work: Vec<Value> = live.iter().copied().collect();
    while let Some(v) = work.pop() {
        if let Some(args) = phi_args.get(&v) {
            for &a in *args {
                if live.insert(a) {
                    work.push(a);
                }
            }
        }
        let lo = ctx.st.highs.get(&v).copied().unwrap_or(v);
        if let Some(&m) = ctx.st.masks.get(&lo) {
            for atom in ctx.st.bools.support(m) {
                if !matches!(atom, Atom::Phi(_) | Atom::QuadLive(_) | Atom::Constant(_)) {
                    for dep in atom.values() {
                        if live.insert(dep) {
                            work.push(dep);
                        }
                    }
                }
            }
        }
        if let Some(&cond) = ctx.mask_scc.get(&v) {
            for atom in ctx.st.bools.support(cond) {
                if !matches!(atom, Atom::Phi(_) | Atom::QuadLive(_) | Atom::Constant(_)) {
                    for dep in atom.values() {
                        if live.insert(dep) {
                            work.push(dep);
                        }
                    }
                }
            }
        }
    }
    live
}

pub(super) fn patch_phis(
    ctx: &mut LowerCtx<'_>,
    cfg: &lower_cfg::CfgPlan,
    rpo: &[BlockId],
    data_phis: &[(SpvId, usize, usize, bool)],
    mask_phi_list: &[(SpvId, usize, usize)],
    made_phi_list: &[(SpvId, usize, usize)],
) -> Result<(), ShaderError> {
    let mut spv_preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    for &blk in rpo {
        for &succ in ctx.b.block_successors(blk) {
            spv_preds.entry(succ).or_default().push(blk);
        }
    }

    let imm_pred_for = |ctx: &LowerCtx<'_>, q: usize, ir_b: usize, spv_b: BlockId| -> Option<BlockId> {
        let tail_q = ctx.tail_map.get(q).copied().flatten()?;
        let mut cur = cfg.resolve_edge_target(q, ir_b);
        if cur == spv_b {
            return Some(tail_q);
        }
        for _ in 0..8 {
            let succs = ctx.b.block_successors(cur);
            if succs.len() == 1 && succs[0] == spv_b {
                return Some(cur);
            }
            if succs.len() == 1 {
                cur = succs[0];
            } else {
                break;
            }
        }
        Some(tail_q)
    };

    for &(phi_id, ir_b, pi) in mask_phi_list {
        let spv_b = cfg.ir_block(ir_b).expect("reachable");
        let phi = &ctx.p.blocks[ir_b].phis[pi];
        let args = ctx.st.phi_masks.get(&phi.value);
        let mut by_pred: HashMap<BlockId, SpvId> = HashMap::new();
        if let Some(mask_args) = args {
            for (n, &q) in ctx.p.blocks[ir_b].preds.iter().enumerate() {
                let Some(pred_blk) = imm_pred_for(ctx, q, ir_b, spv_b) else {
                    continue;
                };
                let saved = ctx.cur;
                if let Some(tail_q) = ctx.tail_map.get(q).copied().flatten() {
                    ctx.cur = tail_q;
                }
                let bit = ctx.eval_bool(mask_args[n]);
                ctx.cur = saved;
                by_pred.entry(pred_blk).or_insert(bit);
            }
        }
        let actual_preds = spv_preds.get(&spv_b).cloned().unwrap_or_default();
        let incoming: Vec<(SpvId, BlockId)> = actual_preds
            .into_iter()
            .map(|p_blk| {
                let val = by_pred
                    .get(&p_blk)
                    .copied()
                    .unwrap_or_else(|| ctx.b.const_bool(false));
                (val, p_blk)
            })
            .collect();
        ctx.b.set_phi_operands(spv_b, phi_id, &incoming);
    }

    if !made_phi_list.is_empty() {
        let live_made = compute_live_made_phis(ctx);
        for &(phi_id, ir_b, pi) in made_phi_list {
            let spv_b = cfg.ir_block(ir_b).expect("reachable");
            let phi = &ctx.p.blocks[ir_b].phis[pi];
            let is_live = live_made.contains(&phi.value);
            let mut by_pred: HashMap<BlockId, SpvId> = HashMap::new();
            for (n, &q) in ctx.p.blocks[ir_b].preds.iter().enumerate() {
                let Some(pred_blk) = imm_pred_for(ctx, q, ir_b, spv_b) else {
                    continue;
                };
                let arg = phi.args[n];
                let val = match ctx.made.get(&arg).copied() {
                    Some(v) => v,
                    None if !is_live => ctx.b.const_u32(0),
                    None => {
                        return Err(ShaderError::Unsupported {
                            offset: ctx.p.blocks[ir_b].offset,
                            what: "a join of values made of scalars without a number",
                        });
                    }
                };
                by_pred.entry(pred_blk).or_insert(val);
            }
            let actual_preds = spv_preds.get(&spv_b).cloned().unwrap_or_default();
            let incoming: Vec<(SpvId, BlockId)> = actual_preds
                .into_iter()
                .map(|p_blk| {
                    let val = by_pred
                        .get(&p_blk)
                        .copied()
                        .unwrap_or_else(|| ctx.b.const_u32(0));
                    (val, p_blk)
                })
                .collect();
            ctx.b.set_phi_operands(spv_b, phi_id, &incoming);
        }
    }

    let live_phis = compute_live_phis(ctx);
    let mut pending_masks: Vec<Value> = Vec::new();
    for &(_, ir_b, pi, is_bool) in data_phis {
        if is_bool {
            continue;
        }
        let spv_b = cfg.ir_block(ir_b).expect("reachable");
        let phi = &ctx.p.blocks[ir_b].phis[pi];
        if !live_phis.contains(&phi.value) {
            continue;
        }
        for (n, &q) in ctx.p.blocks[ir_b].preds.iter().enumerate() {
            if imm_pred_for(ctx, q, ir_b, spv_b).is_none() {
                continue;
            }
            let arg = phi.args[n];
            if matches!(ctx.get(arg), SVal::Missing(_)) {
                pending_masks.push(arg);
            }
        }
    }
    ctx.prebatch_mask_dwords(&pending_masks);

    for &(phi_id, ir_b, pi, is_bool) in data_phis {
        let spv_b = cfg.ir_block(ir_b).expect("reachable");
        let phi = &ctx.p.blocks[ir_b].phis[pi];
        let phi_live = live_phis.contains(&phi.value);
        let mut by_pred: HashMap<BlockId, SpvId> = HashMap::new();
        for (n, &q) in ctx.p.blocks[ir_b].preds.iter().enumerate() {
            let Some(pred_blk) = imm_pred_for(ctx, q, ir_b, spv_b) else {
                continue;
            };
            let arg = phi.args[n];
            let saved = ctx.cur;
            if let Some(tail_q) = ctx.tail_map.get(q).copied().flatten() {
                ctx.cur = tail_q;
            }
            let val = if !phi_live && matches!(ctx.get(arg), SVal::Missing(_)) {
                if is_bool {
                    ctx.b.const_bool(false)
                } else {
                    ctx.b.const_u32(0)
                }
            } else if is_bool {
                ctx.bool_of(arg).unwrap_or_else(|_| ctx.b.const_bool(false))
            } else {
                ctx.u32_of(arg).unwrap_or_else(|_| ctx.b.const_u32(0))
            };
            ctx.cur = saved;
            by_pred.entry(pred_blk).or_insert(val);
        }
        let actual_preds = spv_preds.get(&spv_b).cloned().unwrap_or_default();
        let incoming: Vec<(SpvId, BlockId)> = actual_preds
            .into_iter()
            .map(|p_blk| {
                let val = by_pred.get(&p_blk).copied().unwrap_or_else(|| {
                    if is_bool {
                        ctx.b.const_bool(false)
                    } else {
                        ctx.b.const_u32(0)
                    }
                });
                (val, p_blk)
            })
            .collect();
        ctx.b.set_phi_operands(spv_b, phi_id, &incoming);
    }
    Ok(())
}

pub(super) fn patch_dispatch_edges(
    ctx: &mut LowerCtx<'_>,
    d: Option<&lower_cfg::DispatchPlan>,
    edges: &[lower_cfg::DispatchEdge],
    sm_data_phis: &HashMap<usize, Vec<(SpvId, usize, bool)>>,
    sm_mask_phis: &HashMap<usize, Vec<(SpvId, usize)>>,
    sm_made_phis: &HashMap<usize, Vec<(SpvId, usize)>>,
) -> Result<(), ShaderError> {
    for edge in edges {
        ctx.set_cur(edge.edge_block);
        let pred_idx = ctx.p.blocks[edge.to_ir]
            .preds
            .iter()
            .position(|&p| p == edge.from_ir);
        let mut stores: Vec<(SpvId, SpvId)> = Vec::new();
        if let Some(n) = pred_idx
            && let Some(mphis) = sm_mask_phis.get(&edge.to_ir)
        {
            for &(var, pi) in mphis {
                let phi_val = ctx.p.blocks[edge.to_ir].phis[pi].value;
                let bit = match ctx
                    .st
                    .phi_masks
                    .get(&phi_val)
                    .and_then(|args| args.get(n).copied())
                {
                    Some(b) => ctx.eval_bool(b),
                    None => ctx.b.const_bool(false),
                };
                stores.push((var, bit));
            }
        }
        for (var, val) in stores {
            ctx.b.emit(ctx.cur, op::STORE, &[var, val]);
        }
    }

    let live_made = if sm_made_phis.is_empty() {
        HashSet::new()
    } else {
        compute_live_made_phis(ctx)
    };
    let live_phis = compute_live_phis(ctx);
    let mut pending_masks: Vec<Value> = Vec::new();
    for edge in edges {
        let Some(n) = ctx.p.blocks[edge.to_ir]
            .preds
            .iter()
            .position(|&p| p == edge.from_ir)
        else {
            continue;
        };
        if let Some(dphis) = sm_data_phis.get(&edge.to_ir) {
            for &(_, pi, is_bool) in dphis {
                if is_bool {
                    continue;
                }
                let phi = &ctx.p.blocks[edge.to_ir].phis[pi];
                if !live_phis.contains(&phi.value) {
                    continue;
                }
                let arg = phi.args[n];
                if matches!(ctx.get(arg), SVal::Missing(_)) {
                    pending_masks.push(arg);
                }
            }
        }
    }
    ctx.prebatch_mask_dwords(&pending_masks);

    for edge in edges {
        ctx.set_cur(edge.edge_block);
        let pred_idx = ctx.p.blocks[edge.to_ir]
            .preds
            .iter()
            .position(|&p| p == edge.from_ir);
        let mut stores: Vec<(SpvId, SpvId)> = Vec::new();
        if let Some(n) = pred_idx
            && let Some(dphis) = sm_data_phis.get(&edge.to_ir)
        {
            for &(var, pi, is_bool) in dphis {
                let phi = &ctx.p.blocks[edge.to_ir].phis[pi];
                let arg = phi.args[n];
                let val = if !live_phis.contains(&phi.value)
                    && matches!(ctx.get(arg), SVal::Missing(_))
                {
                    if is_bool {
                        ctx.b.const_bool(false)
                    } else {
                        ctx.b.const_u32(0)
                    }
                } else if is_bool {
                    ctx.bool_of(arg).unwrap_or_else(|_| ctx.b.const_bool(false))
                } else {
                    ctx.u32_of(arg).unwrap_or_else(|_| ctx.b.const_u32(0))
                };
                stores.push((var, val));
            }
        }
        if let Some(n) = pred_idx
            && let Some(mphis) = sm_made_phis.get(&edge.to_ir)
        {
            for &(var, pi) in mphis {
                let phi = &ctx.p.blocks[edge.to_ir].phis[pi];
                let arg = phi.args[n];
                let val = match ctx.made.get(&arg).copied() {
                    Some(v) => v,
                    None if !live_made.contains(&phi.value) => ctx.b.const_u32(0),
                    None => {
                        return Err(ShaderError::Unsupported {
                            offset: ctx.p.blocks[edge.to_ir].offset,
                            what: "a join of values made of scalars without a number",
                        });
                    }
                };
                stores.push((var, val));
            }
        }
        for (var, val) in stores {
            ctx.b.emit(ctx.cur, op::STORE, &[var, val]);
        }
        if let Some(d) = d {
            let next_state = ctx.b.const_u32(edge.to_ir as u32);
            ctx.b.emit(ctx.cur, op::STORE, &[d.state_var, next_state]);
        }
        ctx.b.terminate_branch(ctx.cur, edge.next_block);
    }
    Ok(())
}
